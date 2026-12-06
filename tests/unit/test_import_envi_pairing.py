"""ENVI header/data pairing + background import worker."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("zarr")
pytest.importorskip("scipy")

import zarr  # noqa: E402
from scipy.io import savemat  # noqa: E402

from plant_hsi.core.artifact import ArtifactKind  # noqa: E402
from plant_hsi.core.project import Project  # noqa: E402
from plant_hsi.io.import_pipeline import (  # noqa: E402
    envi_companions,
    group_import_files,
    import_raw_file,
)
from plant_hsi.ui.import_worker import ImportWorker  # noqa: E402

SHAPE = (5, 6, 4)


def _write_envi(folder: Path, name: str = "scene") -> tuple[Path, Path]:
    """Write a minimal but valid ENVI BIP pair (float32)."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    cube = (rng.random(SHAPE, dtype=np.float32) * 0.5 + 0.25).astype("<f4")
    raw = folder / f"{name}.raw"
    raw.write_bytes(cube.tobytes(order="C"))
    hdr = folder / f"{name}.hdr"
    lines, samples, bands = SHAPE
    hdr.write_text(
        "ENVI\n"
        f"samples = {samples}\n"
        f"lines = {lines}\n"
        f"bands = {bands}\n"
        "header offset = 0\n"
        "file type = ENVI Standard\n"
        "data type = 4\n"
        "interleave = bip\n"
        "byte order = 0\n"
        f"data file = {name}.raw\n"
        "wavelength = {400.0, 410.0, 420.0, 430.0}\n",
        encoding="utf-8",
    )
    return hdr, raw


# ------------------------------------------------------------ companionship


def test_header_and_data_files_are_companions(tmp_path) -> None:  # noqa: ANN001
    hdr, raw = _write_envi(tmp_path / "ext")
    assert envi_companions(hdr) == [raw]
    assert envi_companions(raw) == [hdr]


def test_header_finds_extensionless_data_file(tmp_path) -> None:  # noqa: ANN001
    folder = tmp_path / "ext"
    folder.mkdir()
    data = folder / "scene"  # ENVI allows a data file with no extension
    data.write_bytes(b"0" * 16)
    hdr = folder / "scene.hdr"
    hdr.write_text(
        "ENVI\nsamples = 2\nlines = 2\nbands = 1\ndata file = scene\n",
        encoding="utf-8",
    )
    assert data in envi_companions(hdr)


def test_non_envi_file_has_no_companions(tmp_path) -> None:  # noqa: ANN001
    mat = tmp_path / "scene.mat"
    mat.write_bytes(b"x")
    assert envi_companions(mat) == []


# ------------------------------------------------------------------ grouping


def test_selecting_header_and_data_imports_once(tmp_path) -> None:  # noqa: ANN001
    hdr, raw = _write_envi(tmp_path / "ext")
    groups = group_import_files([hdr, raw])
    assert len(groups) == 1
    primary, companions = groups[0]
    assert primary == hdr
    assert companions == [raw]


def test_header_only_pulls_in_its_data_file(tmp_path) -> None:  # noqa: ANN001
    hdr, raw = _write_envi(tmp_path / "ext")
    groups = group_import_files([hdr])
    assert groups == [(hdr, [raw])]


def test_data_only_pulls_in_its_header(tmp_path) -> None:  # noqa: ANN001
    hdr, raw = _write_envi(tmp_path / "ext")
    groups = group_import_files([raw])
    assert groups == [(raw, [hdr])]


def test_plain_files_pass_through(tmp_path) -> None:  # noqa: ANN001
    a = tmp_path / "a.mat"
    b = tmp_path / "b.mat"
    a.write_bytes(b"a")
    b.write_bytes(b"b")
    assert group_import_files([a, b]) == [(a, []), (b, [])]


# ------------------------------------------------------------------- import


def test_envi_pair_import_creates_one_cube_and_copies_both(tmp_path) -> None:  # noqa: ANN001
    prj = Project.create(tmp_path / "p", "envi-import")
    try:
        hdr, raw = _write_envi(tmp_path / "ext")
        produced = import_raw_file(
            prj, hdr, [raw], {"wavelength_start_nm": 400.0, "wavelength_step_nm": 10.0}
        )
        assert produced == 1
        cubes = [a for a in prj.list_artifacts() if a.kind == ArtifactKind.CUBE]
        assert len(cubes) == 1
        assert cubes[0].metadata["shape"] == list(SHAPE)
        assert (prj.root / "datasets" / "scene.hdr").exists()
        assert (prj.root / "datasets" / "scene.raw").exists()
    finally:
        prj.close()


def test_worker_reports_progress_and_imports_all(qapp, tmp_path) -> None:  # noqa: ANN001
    prj = Project.create(tmp_path / "p", "worker")
    try:
        ext = tmp_path / "ext"
        ext.mkdir()
        cube = np.zeros(SHAPE, dtype=np.float32) + 0.5
        groups = []
        for i in range(2):
            path = ext / f"scene{i}.mat"
            savemat(path, {"scene": cube + i})  # distinct bytes → distinct hash
            groups.append((path, []))
        worker = ImportWorker(prj.root, groups)
        progress: list[tuple[int, int]] = []
        completed: list[int] = []
        worker.progress.connect(lambda d, t, n: progress.append((d, t)))
        worker.completed.connect(completed.append)
        worker.run()  # run synchronously; no event loop needed for direct calls
        assert completed == [2]
        assert progress[-1] == (2, 2)
        cubes = [a for a in prj.list_artifacts() if a.kind == ArtifactKind.CUBE]
        assert len(cubes) == 2
    finally:
        prj.close()


def test_gui_selecting_envi_pair_imports_once(qapp, tmp_path, monkeypatch) -> None:  # noqa: ANN001
    from PySide6.QtWidgets import QDialog

    from plant_hsi.ui import main_window as mw

    prj = Project.create(tmp_path / "p", "gui-envi")
    hdr, raw = _write_envi(tmp_path / "ext")

    class _StubDialog:
        def __init__(self, *a, **kw) -> None:
            pass

        def exec(self) -> int:
            return QDialog.DialogCode.Accepted

        def values(self) -> None:
            return None

    monkeypatch.setattr(mw, "WavelengthDialog", _StubDialog)
    monkeypatch.setattr(
        mw.QFileDialog, "getOpenFileNames", lambda *a, **kw: ([str(hdr), str(raw)], "")
    )
    window = mw.MainWindow()
    try:
        window._project = prj
        window._on_import_dataset()
        worker = window._import_worker
        assert worker is not None
        assert worker.wait(15000)
        qapp.processEvents()
        cubes = [a for a in prj.list_artifacts() if a.kind == ArtifactKind.CUBE]
        assert len(cubes) == 1, "selecting .hdr + .raw must not create two cubes"
        assert (prj.root / "datasets" / "scene.raw").exists()
    finally:
        window.close()
        prj.close()


def test_data_only_envi_import_uses_same_stem_header(tmp_path) -> None:  # noqa: ANN001
    prj = Project.create(tmp_path / "p", "envi-data-only")
    try:
        hdr, raw = _write_envi(tmp_path / "ext")
        groups = group_import_files([raw])
        assert groups == [(raw, [hdr])]

        assert import_raw_file(prj, raw, [hdr]) == 1
        cubes = [a for a in prj.list_artifacts() if a.kind == ArtifactKind.CUBE]
        assert len(cubes) == 1
        assert cubes[0].metadata["shape"] == list(SHAPE)
    finally:
        prj.close()


def test_data_only_envi_import_uses_appended_header(tmp_path) -> None:  # noqa: ANN001
    prj = Project.create(tmp_path / "p", "envi-appended-header")
    try:
        hdr, raw = _write_envi(tmp_path / "ext")
        appended = hdr.with_name(f"{raw.name}.hdr")
        hdr.rename(appended)
        assert envi_companions(raw) == [appended]

        assert import_raw_file(prj, raw, [appended]) == 1
        cubes = [a for a in prj.list_artifacts() if a.kind == ArtifactKind.CUBE]
        assert len(cubes) == 1
        assert cubes[0].metadata["shape"] == list(SHAPE)
    finally:
        prj.close()


def test_appended_header_primary_keeps_data_filename(tmp_path) -> None:  # noqa: ANN001
    prj = Project.create(tmp_path / "p", "envi-appended-primary")
    try:
        hdr, raw = _write_envi(tmp_path / "ext")
        appended = hdr.with_name(f"{raw.name}.hdr")
        hdr.rename(appended)

        assert import_raw_file(prj, appended, [raw]) == 1
        assert (prj.root / "datasets" / "scene.raw.hdr").exists()
        assert (prj.root / "datasets" / "scene.raw").exists()
        cubes = [a for a in prj.list_artifacts() if a.kind == ArtifactKind.CUBE]
        assert len(cubes) == 1
        assert cubes[0].metadata["shape"] == list(SHAPE)
    finally:
        prj.close()


def test_deleted_dataset_can_be_imported_again(tmp_path) -> None:  # noqa: ANN001
    prj = Project.create(tmp_path / "p", "reimport-after-delete")
    try:
        source = tmp_path / "ext" / "scene.mat"
        source.parent.mkdir()
        savemat(source, {"scene": np.full(SHAPE, 0.5, dtype=np.float32)})
        assert import_raw_file(prj, source) == 1
        first = next(a for a in prj.list_artifacts() if a.kind == ArtifactKind.CUBE)

        prj.delete_artifact(first.id)
        assert import_raw_file(prj, source) == 1
        cubes = [a for a in prj.list_artifacts() if a.kind == ArtifactKind.CUBE]
        assert len(cubes) == 1
        assert cubes[0].id != first.id
        assert cubes[0].resolve(prj.root).exists()
    finally:
        prj.close()


def test_same_name_mat_files_with_different_content_import_both(tmp_path) -> None:  # noqa: ANN001
    prj = Project.create(tmp_path / "p", "same-name-mat")
    try:
        sources = []
        for index, value in enumerate((0.25, 0.75), start=1):
            folder = tmp_path / f"ext{index}"
            folder.mkdir()
            source = folder / "scene.mat"
            savemat(source, {"scene": np.full(SHAPE, value, dtype=np.float32)})
            sources.append(source)

        assert import_raw_file(prj, sources[0]) == 1
        assert import_raw_file(prj, sources[1]) == 1
        assert import_raw_file(prj, sources[0]) == 0
        cubes = [a for a in prj.list_artifacts() if a.kind == ArtifactKind.CUBE]
        assert len(cubes) == 2
        assert len({a.uri for a in cubes}) == 2
        assert all(":" not in a.uri for a in cubes)  # Windows-safe disambiguation
        means = sorted(
            float(np.asarray(zarr.open_array(str(a.resolve(prj.root)), mode="r")[:]).mean())
            for a in cubes
        )
        assert means == pytest.approx([0.25, 0.75])
    finally:
        prj.close()


def test_same_name_envi_groups_with_same_header_import_both(tmp_path) -> None:  # noqa: ANN001
    """The companion pixels, not just the identical header, decide identity."""
    prj = Project.create(tmp_path / "p", "same-name-envi")
    try:
        hdr1, raw1 = _write_envi(tmp_path / "ext1")
        hdr2, raw2 = _write_envi(tmp_path / "ext2")
        raw2.write_bytes(np.full(SHAPE, 0.75, dtype="<f4").tobytes())
        assert hdr1.read_bytes() == hdr2.read_bytes()

        assert import_raw_file(prj, hdr1, [raw1]) == 1
        assert import_raw_file(prj, hdr2, [raw2]) == 1
        cubes = [a for a in prj.list_artifacts() if a.kind == ArtifactKind.CUBE]
        assert len(cubes) == 2
        assert len({a.uri for a in cubes}) == 2
        means = sorted(
            float(np.asarray(zarr.open_array(str(a.resolve(prj.root)), mode="r")[:]).mean())
            for a in cubes
        )
        expected = sorted(
            float(np.fromfile(raw, dtype="<f4").mean()) for raw in (raw1, raw2)
        )
        assert means == pytest.approx(expected)
    finally:
        prj.close()
