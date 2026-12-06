"""Import-time wavelength settings: start/step expansion + the import dialog."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("zarr")

from scipy.io import savemat  # noqa: E402

from plant_hsi.core.artifact import ArtifactKind, ArtifactRef  # noqa: E402
from plant_hsi.core.project import Project  # noqa: E402
from plant_hsi.io.spec import wavelength_from_start_step  # noqa: E402


def _cube(bands: int = 4) -> np.ndarray:
    rng = np.random.default_rng(0)
    return (rng.random((5, 6, bands), dtype=np.float32) * 0.5 + 0.25).astype(np.float32)


def _project_with_mat(tmp_path, bands: int = 4) -> tuple[Project, ArtifactRef]:
    cube = _cube(bands)
    prj = Project.create(tmp_path / "project", "wl-test")
    src = prj.root / "datasets" / "scene.mat"
    savemat(src, {"scene": cube})
    raw = ArtifactRef(id="", kind=ArtifactKind.RAW, name=src.name, uri="datasets/scene.mat")
    prj.add_artifact(raw)
    return prj, raw


def _spec_path_for(cube_art: ArtifactRef, prj: Project) -> Path:
    """The ``*.spec.json`` sidecar stored next to an imported CUBE zarr dir."""
    zarr_dir = cube_art.resolve(prj.root)
    return zarr_dir.parent / f"{zarr_dir.stem}.spec.json"


# ------------------------------------------------------------------ pure logic


def test_wavelength_from_start_step_is_constant_spacing() -> None:
    assert wavelength_from_start_step(400.0, 2.5, 3) == [400.0, 402.5, 405.0]


@pytest.mark.parametrize(("bands", "step"), [(0, 2.5), (-3, 2.5), (5, 0.0), (5, -1.0)])
def test_wavelength_from_start_step_rejects_impossible_input(bands: int, step: float) -> None:
    with pytest.raises(ValueError):
        wavelength_from_start_step(400.0, step, bands)


# ------------------------------------------------------------- import step


def test_import_step_expands_start_and_step_to_band_count(tmp_path) -> None:
    prj, raw = _project_with_mat(tmp_path, bands=4)
    try:
        result = prj.run_step(
            "io.import_dataset",
            [raw],
            params={"wavelength_start_nm": 400.0, "wavelength_step_nm": 3.0},
        )
        assert result.ok, result.run.error
        spec = json.loads(_spec_path_for(result.outputs[0], prj).read_text(encoding="utf-8"))
        assert spec["wavelength_nm"] == [400.0, 403.0, 406.0, 409.0]
        assert "start 400 nm" in spec["notes"]
        assert "auto-assumed" not in spec["notes"]
    finally:
        prj.close()


def test_import_step_uses_file_band_count_not_dialog_guess(tmp_path) -> None:
    """A cube with 6 bands must get 6 wavelengths even if the user typed a
    step sized for a different sensor."""
    prj, raw = _project_with_mat(tmp_path, bands=6)
    try:
        result = prj.run_step(
            "io.import_dataset",
            [raw],
            params={"wavelength_start_nm": 500.0, "wavelength_step_nm": 10.0},
        )
        assert result.ok, result.run.error
        spec = json.loads(_spec_path_for(result.outputs[0], prj).read_text(encoding="utf-8"))
        assert spec["wavelength_nm"] == [500.0, 510.0, 520.0, 530.0, 540.0, 550.0]
    finally:
        prj.close()


def test_import_step_without_wavelength_params_keeps_default_guess(tmp_path) -> None:
    prj, raw = _project_with_mat(tmp_path, bands=4)
    try:
        result = prj.run_step("io.import_dataset", [raw])
        assert result.ok, result.run.error
        spec = json.loads(_spec_path_for(result.outputs[0], prj).read_text(encoding="utf-8"))
        assert spec["wavelength_nm"][0] == pytest.approx(400.0)
        assert spec["wavelength_nm"][-1] == pytest.approx(950.0)
    finally:
        prj.close()


# ------------------------------------------------------------------- dialog


def test_dialog_defaults_to_not_overriding(qapp) -> None:  # noqa: ANN001
    from plant_hsi.ui.wavelength_dialog import WavelengthDialog

    dialog = WavelengthDialog(None, band_count=204, file_count=3)
    assert dialog.values() is None
    assert not dialog.start_spin.isEnabled()


def test_dialog_returns_custom_start_and_step(qapp) -> None:  # noqa: ANN001
    from plant_hsi.ui.wavelength_dialog import WavelengthDialog

    dialog = WavelengthDialog(None, band_count=204)
    dialog.custom_check.setChecked(True)
    dialog.start_spin.setValue(400.0)
    dialog.step_spin.setValue(3.0)
    assert dialog.start_spin.isEnabled()
    assert dialog.values() == (400.0, 3.0)
    assert dialog.bands_label.text() == "204"
    assert dialog.end_label.text() == "1009.00 nm"


def test_dialog_handles_unknown_band_count(qapp) -> None:  # noqa: ANN001
    from plant_hsi.ui.wavelength_dialog import WavelengthDialog

    dialog = WavelengthDialog(None, band_count=None)
    assert dialog.bands_label.text() == "按文件自动识别"
    assert dialog.end_label.text() == "按文件自动计算"


def test_main_window_import_passes_dialog_values_to_step(
    qapp, tmp_path, monkeypatch
) -> None:  # noqa: ANN001
    """Guard the wiring: whatever the dialog returns must reach the step."""
    from PySide6.QtWidgets import QDialog

    from plant_hsi.ui import main_window as mw

    prj, _ = _project_with_mat(tmp_path, bands=3)
    src = prj.root / "datasets" / "scene.mat"

    class _StubDialog:
        def __init__(self, *a, **kw) -> None:
            self.band_count = kw.get("band_count")

        def exec(self) -> int:
            return QDialog.DialogCode.Accepted

        def values(self) -> tuple[float, float]:
            return 700.0, 4.0

    monkeypatch.setattr(mw, "WavelengthDialog", _StubDialog)
    monkeypatch.setattr(mw.QFileDialog, "getOpenFileNames", lambda *a, **kw: ([str(src)], ""))

    window = mw.MainWindow()
    try:
        window._project = prj
        window._on_import_dataset()
        worker = window._import_worker
        assert worker is not None, "import should run on a background worker"
        assert worker.wait(15000)
        qapp.processEvents()
        cubes = [a for a in prj.list_artifacts() if a.kind == ArtifactKind.CUBE]
        spec = json.loads(_spec_path_for(cubes[-1], prj).read_text(encoding="utf-8"))
        assert spec["wavelength_nm"] == [700.0, 704.0, 708.0]
        assert "起始 700 nm" in window.statusBar().currentMessage()
    finally:
        window.close()
        prj.close()
