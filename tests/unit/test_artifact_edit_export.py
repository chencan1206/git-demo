"""Rename / re-wavelength / export: the edit-and-save half of dataset CRUD."""

from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("zarr")

from plant_hsi.core.artifact import ArtifactKind, ArtifactRef  # noqa: E402
from plant_hsi.core.project import Project  # noqa: E402
from plant_hsi.io.spec import DatasetSpec, write_zarr  # noqa: E402

N_BANDS = 6


def _project(tmp_path) -> tuple[Project, ArtifactRef]:
    prj = Project.create(tmp_path / "prj", "edit-test")
    cube = np.random.default_rng(0).random((5, 8, N_BANDS), dtype=np.float32)
    spec = DatasetSpec(
        source_path="synthetic",
        format="mat",
        shape=cube.shape,
        wavelength_nm=list(np.linspace(400, 950, N_BANDS)),
    )
    write_zarr(cube, prj.root / "runs" / "scene.zarr", spec)
    art = prj.add_artifact(
        ArtifactRef(id="", kind=ArtifactKind.CUBE, name="scene", uri="runs/scene.zarr")
    )
    return prj, art


def test_rename_updates_the_label_only(tmp_path) -> None:
    prj, art = _project(tmp_path)
    try:
        prj.rename_artifact(art.id, "  叶片-01  ")
        got = prj.get_artifact(art.id)
        assert got is not None
        assert got.name == "叶片-01"
        assert art.resolve(prj.root).is_dir(), "renaming must not touch files"
        with pytest.raises(ValueError):
            prj.rename_artifact(art.id, "   ")
        with pytest.raises(ValueError):
            prj.rename_artifact("art_9999", "x")
    finally:
        prj.close()


def test_set_wavelengths_rewrites_the_axis(tmp_path) -> None:
    prj, art = _project(tmp_path)
    try:
        axis = [400.0 + 2.71 * i for i in range(N_BANDS)]
        prj.set_wavelengths(art.id, axis)
        import json

        meta = json.loads((art.resolve(prj.root) / ".phs_meta.json").read_text())
        assert meta["wavelength_nm"] == pytest.approx(axis)
        assert "edited after import" in meta["notes"]
        with pytest.raises(ValueError):
            prj.set_wavelengths(art.id, [1.0, 2.0])  # wrong band count
    finally:
        prj.close()


def test_set_wavelengths_rejects_non_cube(tmp_path) -> None:
    prj, art = _project(tmp_path)
    try:
        raw = prj.add_artifact(
            ArtifactRef(id="", kind=ArtifactKind.RAW, name="r", uri="datasets/r.tif")
        )
        with pytest.raises(ValueError):
            prj.set_wavelengths(raw.id, [1.0] * N_BANDS)
    finally:
        prj.close()


@pytest.fixture(scope="module")
def qapp():  # noqa: ANN201
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_view_export_png_uses_native_resolution(qapp, tmp_path) -> None:  # noqa: ANN001
    from PySide6.QtGui import QImage

    from plant_hsi.ui.hsi_view import HsiImageView

    cube = np.random.default_rng(1).random((5, 8, N_BANDS), dtype=np.float32)
    view = HsiImageView(cube, wavelength_nm=list(np.linspace(400, 950, N_BANDS)))
    try:
        view.resize(120, 90)  # far smaller than the cube, to prove no thumbnail export
        view.show()
        qapp.processEvents()
        path = str(tmp_path / "view.png")
        assert view.export_png(path)
        img = QImage(path)
        assert (img.width(), img.height()) == (8, 5)
    finally:
        view.close()


def test_preprocess_saves_and_exports_spectra(qapp, tmp_path) -> None:  # noqa: ANN001
    from plant_hsi.ui.preprocess_panel import PreprocessPanel

    prj, art = _project(tmp_path)
    panel = PreprocessPanel()
    try:
        panel.set_context(prj, art.name, [art.id])
        wl = [400.0 + 10.0 * i for i in range(N_BANDS)]
        panel.bind(np.arange(3 * N_BANDS, dtype=np.float32).reshape(3, N_BANDS), wl)
        assert panel.btn_save_project.isEnabled()
        assert panel.btn_export_csv.isEnabled()

        x, processed = panel.current_spectra()
        assert x.shape == (3, N_BANDS)
        assert processed is False

        csv_path = tmp_path / "out.csv"
        panel._write_csv(csv_path)
        header = csv_path.read_text().splitlines()[0].split(",")
        assert header[0] == "sample_id"
        assert header[1] == "400.000nm"
        assert len(header) == N_BANDS + 1

        panel._on_save_to_project()
        qapp.processEvents()
        names = [a.name for a in prj.list_artifacts() if a.kind == ArtifactKind.SPECTRA]
        assert names == ["scene_spectra_raw"]
        saved = prj.list_artifacts()[-1]
        assert saved.parents == [art.id]
        assert saved.resolve(prj.root).exists()
        assert saved.metadata["n_samples"] == 3

        panel.apply_preview()
        _, processed = panel.current_spectra()
        assert processed is False, "an empty chain must not masquerade as preprocessing"

        panel.add_operator("sg", window=5, polyorder=2)
        panel.apply_preview()
        x2, processed = panel.current_spectra()
        assert processed is True
        assert x2.shape == (3, N_BANDS)

        panel._on_save_to_project()
        names = [a.name for a in prj.list_artifacts() if a.kind == ArtifactKind.SPECTRA]
        assert "scene_spectra_preprocessed" in names
    finally:
        panel.close()
        prj.close()


def test_preprocess_save_buttons_follow_binding(qapp) -> None:  # noqa: ANN001
    from plant_hsi.ui.preprocess_panel import PreprocessPanel

    panel = PreprocessPanel()
    try:
        assert not panel.btn_save_project.isEnabled()
        assert not panel.btn_export_csv.isEnabled()
        panel.bind(np.ones((2, N_BANDS), dtype=np.float32), None)
        assert panel.btn_save_project.isEnabled()
        panel.unbind()
        assert not panel.btn_save_project.isEnabled()
    finally:
        panel.close()
