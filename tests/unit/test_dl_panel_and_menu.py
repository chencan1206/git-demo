"""DL panel scoping / torch notice, and the dataset-edit menu slots."""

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


@pytest.fixture(scope="module")
def qapp():  # noqa: ANN201
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _cube(prj: Project, name: str) -> ArtifactRef:
    cube = np.random.default_rng(0).random((4, 5, N_BANDS), dtype=np.float32)
    spec = DatasetSpec(
        source_path="synthetic",
        format="mat",
        shape=cube.shape,
        wavelength_nm=list(np.linspace(400, 950, N_BANDS)),
    )
    write_zarr(cube, prj.root / "runs" / f"{name}.zarr", spec)
    return prj.add_artifact(
        ArtifactRef(id="", kind=ArtifactKind.CUBE, name=name, uri=f"runs/{name}.zarr")
    )


def _mask(prj: Project, name: str, parents: list[str]) -> ArtifactRef:
    uri = f"artifacts/masks/{name}.npy"
    path = prj.root / uri
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.zeros((4, 5), dtype=np.uint8))
    return prj.add_artifact(
        ArtifactRef(id="", kind=ArtifactKind.MASK, name=name, uri=uri, parents=list(parents))
    )


# ------------------------------------------------------------------ DL panel


def test_dl_panel_explains_missing_torch(qapp, monkeypatch) -> None:  # noqa: ANN001
    from plant_hsi.ui import dl_panel as mod

    monkeypatch.setattr(mod, "_torch_status", lambda: (False, "No module named 'torch'"))
    panel = mod.DeepLearningPanel()
    try:
        assert panel._torch_ok is False
        # Patch building does not need torch, so it must stay available.
        panel._project = object()
        panel._cube = object()
        panel._sync_actions()
        assert panel.btn_patch.isEnabled()
        assert not panel.btn_train.isEnabled()
        assert not panel.btn_infer.isEnabled()
        assert not panel.btn_explain.isEnabled()
        text = " ".join(label.text() for label in panel.findChildren(mod.QLabel))
        assert "PyTorch" in text and "pip install torch" in text
    finally:
        panel.close()


def test_mask_combo_prefers_this_cube_labels(qapp, tmp_path) -> None:  # noqa: ANN001
    from plant_hsi.ui.dl_panel import DeepLearningPanel

    prj = Project.create(tmp_path / "p", "dl")
    try:
        mine = _cube(prj, "leafA")
        other = _cube(prj, "leafB")
        mask_a = _mask(prj, "leafA_mask", [mine.id])
        _mask(prj, "leafA_labels", [mask_a.id])  # labels hang off the mask
        _mask(prj, "leafB_mask", [other.id])

        panel = DeepLearningPanel()
        panel.bind(prj, mine)
        items = [panel.mask_combo.itemText(i) for i in range(panel.mask_combo.count())]
        assert items[0] == "leafA_labels", "labels must be listed first"
        assert "leafA_mask" in items
        assert "leafB_mask（其他数据集）" in items
        assert panel.mask_combo.currentData() is not None
        own = [t for t in items if "其他数据集" not in t]
        assert sorted(own) == ["leafA_labels", "leafA_mask"]
        panel.close()
    finally:
        prj.close()


def test_mask_combo_placeholder_when_no_masks(qapp, tmp_path) -> None:  # noqa: ANN001
    from plant_hsi.ui.dl_panel import DeepLearningPanel

    prj = Project.create(tmp_path / "p", "dl-empty")
    try:
        cube = _cube(prj, "leafC")
        panel = DeepLearningPanel()
        panel.bind(prj, cube)
        assert panel.mask_combo.count() == 1
        assert "暂无标签图" in panel.mask_combo.itemText(0)
        panel.close()
    finally:
        prj.close()


# ------------------------------------------------------- main-window actions


def _window(prj: Project):  # noqa: ANN202
    from plant_hsi.ui.main_window import MainWindow

    win = MainWindow()
    win._project = prj
    win._refresh_resource_tree()
    return win


def test_rename_action_updates_tree_and_tab(qapp, tmp_path, monkeypatch) -> None:  # noqa: ANN001
    from PySide6.QtWidgets import QInputDialog


    prj = Project.create(tmp_path / "p", "ui")
    try:
        cube = _cube(prj, "scene")
        win = _window(prj)
        datasets = win.tree.topLevelItem(0).child(0)
        win.tree.setCurrentItem(datasets.child(0))
        win._open_dataset_for_item(datasets.child(0))
        qapp.processEvents()

        monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("改名后", True))
        win._on_rename_selected()
        qapp.processEvents()

        assert prj.get_artifact(cube.id).name == "改名后"
        assert win.tabs.tabText(0) == "改名后"
        # The tree is rebuilt, so re-read it instead of holding the old item.
        fresh = win.tree.topLevelItem(0).child(0)
        assert fresh.child(0).text(0) == "改名后"
        win.close()
    finally:
        prj.close()


def test_properties_action_reports_shape(qapp, tmp_path, monkeypatch) -> None:  # noqa: ANN001
    from plant_hsi.ui import main_window as mw

    prj = Project.create(tmp_path / "p", "props")
    try:
        _cube(prj, "scene")
        win = _window(prj)
        win.tree.setCurrentItem(win.tree.topLevelItem(0).child(0).child(0))

        seen: list[str] = []
        monkeypatch.setattr(mw.QMessageBox, "exec", lambda self: seen.append(self.text()))
        win._on_show_properties()

        assert seen, "properties dialog was not shown"
        body = seen[0]
        assert "(4, 5, 6)" in body
        assert "float32" in body
        assert "400.00" in body and "950.00" in body
        win.close()
    finally:
        prj.close()


def test_edit_wavelength_action_rewrites_axis(qapp, tmp_path, monkeypatch) -> None:  # noqa: ANN001
    from plant_hsi.ui.wavelength_dialog import WavelengthDialog

    prj = Project.create(tmp_path / "p", "wl")
    try:
        cube = _cube(prj, "scene")
        win = _window(prj)
        win.tree.setCurrentItem(win.tree.topLevelItem(0).child(0).child(0))

        monkeypatch.setattr(WavelengthDialog, "exec", lambda self: 1)
        monkeypatch.setattr(WavelengthDialog, "values", lambda self: (500.0, 10.0))
        win._on_edit_wavelength()

        _, wl = win._load_cube_for(prj.get_artifact(cube.id))
        assert wl is not None
        assert wl[0] == pytest.approx(500.0)
        assert wl[1] == pytest.approx(510.0)
        assert len(wl) == N_BANDS
        win.close()
    finally:
        prj.close()


def test_export_view_png_writes_file(qapp, tmp_path, monkeypatch) -> None:  # noqa: ANN001
    from PySide6.QtGui import QImage
    from PySide6.QtWidgets import QFileDialog

    prj = Project.create(tmp_path / "p", "png")
    try:
        _cube(prj, "scene")
        win = _window(prj)
        win.tree.setCurrentItem(win.tree.topLevelItem(0).child(0).child(0))
        win._open_dataset_for_item(win.tree.topLevelItem(0).child(0).child(0))
        qapp.processEvents()

        out = tmp_path / "shot.png"
        monkeypatch.setattr(
            QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(out), ""))
        )
        win._on_export_view_png()

        assert out.exists()
        img = QImage(str(out))
        assert (img.width(), img.height()) == (5, 4)
        win.close()
    finally:
        prj.close()
