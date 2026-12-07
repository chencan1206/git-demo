"""Regression tests for the second hardening pass:

* shared-directory delete guard (legacy artifacts)
* MAT axis detection on rectangular spatial-first cubes
* strict feature-name validation at prediction time
* order-sensitive cache keys (merge)
* ENVI scientific-notation wavelengths
* sliding-window inference on images smaller than the patch
* self-contained remote training packages
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from plant_hsi.core.artifact import ArtifactKind, ArtifactRef
from plant_hsi.core.project import Project
from plant_hsi.core.registry import Step


# --------------------------------------------------------------- delete guard
def test_delete_artifact_refuses_shared_runs_dir(tmp_path: Path) -> None:
    prj = Project.create(tmp_path / "p", "t")
    try:
        runs = prj.root / "runs"
        runs.mkdir(parents=True, exist_ok=True)
        keep = runs / "important.txt"
        keep.write_text("x", encoding="utf-8")
        legacy = prj.add_artifact(
            ArtifactRef(id="", kind=ArtifactKind.OTHER, name="legacy", uri="runs")
        )
        prj.delete_artifact(legacy.id)
        assert prj.get_artifact(legacy.id) is None
        assert runs.exists(), "shared runs/ directory must never be removed"
        assert keep.exists(), "unrelated files in runs/ must survive"
    finally:
        prj.close()


# ------------------------------------------------------------------ MAT axes
def test_mat_axis_keeps_rectangular_spatial_first() -> None:
    from plant_hsi.io.mat_reader import _squeeze_and_transpose

    arr = np.zeros((200, 100, 20), dtype=np.float32)  # (y, x, band)
    assert _squeeze_and_transpose(arr).shape == (200, 100, 20)


def test_mat_axis_transposes_band_first() -> None:
    from plant_hsi.io.mat_reader import _squeeze_and_transpose

    arr = np.zeros((20, 200, 100), dtype=np.float32)  # (band, y, x)
    assert _squeeze_and_transpose(arr).shape == (200, 100, 20)


def test_mat_axis_keeps_ambiguous_near_cubic() -> None:
    from plant_hsi.io.mat_reader import _squeeze_and_transpose

    arr = np.zeros((5, 6, 6), dtype=np.float32)  # tiny but spatial-first
    assert _squeeze_and_transpose(arr).shape == (5, 6, 6)


# ------------------------------------------------------- prediction validation
def test_predict_rejects_missing_feature_columns(tmp_path: Path) -> None:
    pytest.importorskip("sklearn")
    from sklearn.ensemble import RandomForestClassifier

    from plant_hsi.modeling.persistence import save_bundle

    prj = Project.create(tmp_path / "p", "t")
    try:
        x = np.array([[0.0, 1.0], [1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
        y = np.array(["low", "high", "low", "high"])
        model = RandomForestClassifier(n_estimators=5, random_state=0).fit(x, y)
        bundle_path = prj.root / "artifacts" / "m.pkl"
        save_bundle(
            bundle_path,
            model,
            task="classification",
            algorithm="rf",
            feature_names=["b0", "b1"],
            classes=["high", "low"],
        )
        model_art = prj.add_artifact(
            ArtifactRef(
                id="",
                kind=ArtifactKind.MODEL,
                name="m",
                uri="artifacts/m.pkl",
            )
        )
        csv = prj.root / "artifacts" / "new.csv"
        pd.DataFrame({"b0": [0.0, 1.0], "b2": [1.0, 0.0]}).to_csv(csv, index=False)
        spec = prj.add_artifact(
            ArtifactRef(
                id="",
                kind=ArtifactKind.SPECTRA,
                name="new",
                uri="artifacts/new.csv",
            )
        )
        result = prj.run_step("ml.predict", [model_art, spec], params={})
        assert not result.ok, "missing feature column must not predict silently"
        assert "缺少" in (result.run.error or "")
    finally:
        prj.close()


# ------------------------------------------------------ order-sensitive cache
class _OrderedStep(Step):
    name = "dummy.ordered"
    order_sensitive = True

    def _execute(self, inputs, out_dir, project_root, params, seed):  # noqa: ANN001
        return []


class _CommutativeStep(Step):
    name = "dummy.commutative"

    def _execute(self, inputs, out_dir, project_root, params, seed):  # noqa: ANN001
        return []


def _ref(aid: str) -> ArtifactRef:
    return ArtifactRef(id=aid, kind=ArtifactKind.SPECTRA, name=aid, uri=f"x/{aid}.csv", hash=aid)


def test_order_sensitive_cache_key_keeps_input_order() -> None:
    a, b = _ref("a"), _ref("b")
    ordered = _OrderedStep()
    assert ordered._cache_key([a, b], {}, 0) != ordered._cache_key([b, a], {}, 0)
    commutative = _CommutativeStep()
    assert commutative._cache_key([a, b], {}, 0) == commutative._cache_key([b, a], {}, 0)


# ------------------------------------------------------- ENVI wavelength parsing
def test_parse_wavelength_supports_scientific_notation() -> None:
    from plant_hsi.io.spec import parse_wavelength_from_text

    assert parse_wavelength_from_text("{4.0e2, 5.0e2, 6.0e2}", 3) == [400.0, 500.0, 600.0]


# ------------------------------------------------------------ sliding window
def test_sliding_window_handles_image_smaller_than_patch(monkeypatch) -> None:  # noqa: ANN001
    fake = types.ModuleType("plant_hsi.dl.bundle")

    def fake_predict(bundle, patches):  # noqa: ANN001
        n = patches.shape[0]
        return np.zeros(n, dtype=int), np.full((n, 2), 0.5, dtype=np.float32)

    fake.predict_bundle = fake_predict
    monkeypatch.setitem(sys.modules, "plant_hsi.dl.bundle", fake)

    from plant_hsi.predict.sliding_window import predict_full_image

    cube = np.random.default_rng(0).random((5, 6, 3), dtype=np.float32)
    labels, probs = predict_full_image(cube, {"classes": ["a", "b"]}, patch_size=15, stride=7)
    assert labels.shape == (5, 6)
    assert probs.shape == (5, 6, 2)
    assert np.isfinite(probs).all()


# --------------------------------------------------------- remote train package
def test_export_package_copies_patchset(tmp_path: Path) -> None:
    from plant_hsi.dl.remote import export_package

    src = tmp_path / "ps"
    src.mkdir()
    np.save(src / "patches.npy", np.zeros((2, 3, 5, 5), dtype=np.float32))
    (src / "index.csv").write_text("label\nA\nB\n", encoding="utf-8")
    (src / "meta.json").write_text("{}", encoding="utf-8")

    pkg = export_package(src, tmp_path / "pkg", {"epochs": 1}, seed=1)
    data = json.loads(pkg.read_text(encoding="utf-8"))
    assert data["patchset"] == "patchset"
    assert not Path(data["patchset"]).is_absolute()
    assert (tmp_path / "pkg" / "patchset" / "patches.npy").exists()
    assert (tmp_path / "pkg" / "patchset" / "index.csv").exists()
