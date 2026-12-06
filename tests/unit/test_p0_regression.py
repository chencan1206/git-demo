"""Regression tests for the P0 fixes: shared output directory, artifact
overwrite on re-run, and batch-statistic preprocessing leakage / degeneracy.

These exercises drive the real ``Project.run_step`` pipeline (no mocks) so a
regression in output-path isolation or preprocessing fitting is caught here.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import zarr

from plant_hsi.core.artifact import ArtifactKind, ArtifactRef
from plant_hsi.core.project import Project
from plant_hsi.io.spec import DatasetSpec, write_zarr


def _make_cube(prj: Project, name: str, cube: np.ndarray, wl: list[float]) -> ArtifactRef:
    zdir = prj.root / "datasets" / f"{name}.zarr"
    spec = DatasetSpec(source_path=name, format="zarr", shape=cube.shape, wavelength_nm=wl)
    write_zarr(cube, zdir, spec)
    return prj.add_artifact(
        ArtifactRef(
            id="",
            kind=ArtifactKind.CUBE,
            name=name,
            uri=str(zdir.relative_to(prj.root)).replace("\\", "/"),
            metadata={"wavelength_nm": wl},
        )
    )


def _make_mask(prj: Project, name: str, mask: np.ndarray) -> ArtifactRef:
    zdir = prj.root / "datasets" / f"{name}.zarr"
    arr = zarr.open_array(str(zdir), mode="w", shape=mask.shape, dtype="u1")
    arr[:] = mask.astype(np.uint8)
    return prj.add_artifact(
        ArtifactRef(
            id="",
            kind=ArtifactKind.MASK,
            name=name,
            uri=str(zdir.relative_to(prj.root)).replace("\\", "/"),
        )
    )


def test_segment_runs_with_different_params_do_not_overwrite(tmp_path: Path) -> None:
    prj = Project.create(tmp_path / "p", "t")
    cube = np.random.default_rng(0).random((12, 12, 5), dtype=np.float32)
    wl = [400.0, 420.0, 440.0, 460.0, 480.0]
    ca = _make_cube(prj, "c", cube, wl)

    base = {"ref_source": "spectra", "ref_spectrum": [0.5] * 5, "threshold_method": "fixed"}
    r1 = prj.run_step("segment.threshold", [ca], params={**base, "threshold_value": 0.2}, seed=0)
    r2 = prj.run_step("segment.threshold", [ca], params={**base, "threshold_value": 0.8}, seed=0)
    assert r1.ok and r2.ok, (r1.run.error, r2.run.error)

    m1, m2 = r1.outputs[0], r2.outputs[0]
    assert m1.uri != m2.uri, "different params must not share an output URI"
    a1 = np.asarray(zarr.open_array(str(m1.resolve(prj.root)), mode="r")[:])
    a2 = np.asarray(zarr.open_array(str(m2.resolve(prj.root)), mode="r")[:])
    assert not np.array_equal(a1, a2), "the first run's file must not be overwritten"
    prj.close()


def test_patchset_lives_in_isolated_subdir_and_delete_keeps_runs(tmp_path: Path) -> None:
    prj = Project.create(tmp_path / "p", "t")
    cube = np.random.default_rng(1).random((16, 16, 5), dtype=np.float32)
    wl = [400.0, 420.0, 440.0, 460.0, 480.0]
    ca = _make_cube(prj, "c", cube, wl)
    mask = np.zeros((16, 16), dtype=np.uint8)
    mask[4:12, 4:12] = 1
    ma = _make_mask(prj, "m", mask)

    r = prj.run_step(
        "features.patchset", [ca, ma], params={"patch_size": 3, "stride": 2, "class_map": {"1": "A"}}, seed=1
    )
    assert r.ok, r.run.error
    ps = r.outputs[0]

    # The old bug registered the patchset as the whole "runs" directory.
    assert ps.uri != "runs"
    assert ps.uri.startswith("runs/")
    sub = ps.resolve(prj.root)
    assert sub.is_dir()
    assert (sub / "patches.npy").exists()

    sentinel = prj.root / "runs" / ".keep_me"
    sentinel.write_text("x")
    prj.delete_artifact(ps.id)

    assert (prj.root / "runs").exists(), "deleting a patchset must not wipe runs/"
    assert sentinel.exists(), "unrelated files in runs/ must survive artifact deletion"
    prj.close()


def test_standardize_single_sample_prediction_uses_train_stats(tmp_path: Path) -> None:
    prj = Project.create(tmp_path / "p", "t")
    rng = np.random.default_rng(0)
    rows: list[dict[str, float | str]] = []
    for i in range(80):
        if i % 2 == 0:
            rows.append({"b0": float(rng.normal(100, 5)), "b1": float(rng.normal(0, 5)), "class": "low"})
        else:
            rows.append({"b0": float(rng.normal(0, 5)), "b1": float(rng.normal(100, 5)), "class": "high"})
    df = pd.DataFrame(rows)
    csv = prj.root / "artifacts" / "train.csv"
    csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv, index=False, encoding="utf-8-sig")
    spec = prj.add_artifact(
        ArtifactRef(
            id="",
            kind=ArtifactKind.SPECTRA,
            name="train",
            uri="artifacts/train.csv",
            metadata={"class_column": "class"},
        )
    )
    chain = {"version": 1, "ops": [{"kind": "standardize", "params": {}}]}
    tr = prj.run_step(
        "ml.train",
        [spec],
        params={
            "task": "classification",
            "algorithm": "rf",
            "label_column": "class",
            "test_size": 0.3,
            "val_size": 0.0,
            "cv_folds": 2,
            "model_params": {"n_estimators": 30},
            "preprocess_chain": chain,
        },
        seed=7,
    )
    assert tr.ok, tr.run.error

    # Two very different single spectra: with the old (leaky, stateless) chain
    # each was re-standardised against itself and both collapsed to the same
    # prediction. With fitted stats they must be told apart.
    pred_df = pd.DataFrame(
        [
            {"b0": 0.0, "b1": 0.0, "class": "?"},
            {"b0": 100.0, "b1": 200.0, "class": "?"},
        ]
    )
    pcsv = prj.root / "artifacts" / "pred.csv"
    pred_df.to_csv(pcsv, index=False, encoding="utf-8-sig")
    pa = prj.add_artifact(
        ArtifactRef(
            id="",
            kind=ArtifactKind.SPECTRA,
            name="pred",
            uri="artifacts/pred.csv",
            metadata={"class_column": "class"},
        )
    )
    model = tr.outputs[0]
    pr = prj.run_step("ml.predict", [model, pa], params={"label_column": "class"}, seed=0)
    assert pr.ok, pr.run.error
    out_art = next(a for a in pr.outputs if a.kind == ArtifactKind.OTHER)
    out_df = pd.read_csv(out_art.resolve(prj.root), encoding="utf-8-sig")
    preds = out_df["prediction"].tolist()
    assert preds[0] != preds[1], "fitted standardize must distinguish these spectra"
    prj.close()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
