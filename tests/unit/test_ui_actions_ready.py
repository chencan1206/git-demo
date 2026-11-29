"""Menu actions must explain themselves, and the tree must open every artifact kind."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("zarr")

from plant_hsi.core.artifact import ArtifactKind, ArtifactRef  # noqa: E402
from plant_hsi.core.project import Project  # noqa: E402
from plant_hsi.io.spec import DatasetSpec, write_zarr  # noqa: E402

N_BANDS = 6


@pytest.fixture(autouse=True)
def _no_modal_dialogs(monkeypatch):  # noqa: ANN001, ANN202
    """Never let a static QMessageBox helper block the headless run."""
    from PySide6.QtWidgets import QMessageBox

    monkeypatch.setattr(QMessageBox, "exec", lambda self: 0)
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(
        QMessageBox, "critical", staticmethod(lambda *a, **k: print("[CRITICAL]", a[1:3]))
    )
    monkeypatch.setattr(
        QMessageBox,
        "question",
        staticmethod(lambda *a, **k: QMessageBox.StandardButton.Yes),
    )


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


def _spectra_csv(prj: Project, name: str, rows: int = 6) -> ArtifactRef:
    """Same header style our exporters write: ``mean_400.0nm`` + BOM."""
    uri = f"artifacts/spectra/{name}.csv"
    path = prj.root / uri
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [f"mean_{400 + i * 10:.1f}nm" for i in range(N_BANDS)]
    frame = pd.DataFrame(
        {column: np.arange(rows, dtype=float) + i for i, column in enumerate(columns)}
    )
    frame.insert(0, "sort_order", np.arange(1, rows + 1))
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    return prj.add_artifact(
        ArtifactRef(id="", kind=ArtifactKind.SPECTRA, name=name, uri=uri)
    )


def _find(tree, name: str):  # noqa: ANN001, ANN202
    stack = [tree.topLevelItem(i) for i in range(tree.topLevelItemCount())]
    while stack:
        item = stack.pop()
        if item.text(0) == name:
            return item
        stack.extend(item.child(i) for i in range(item.childCount()))
    return None


def _trigger(win, menu_text: str, action_text: str) -> None:  # noqa: ANN001
    menu = next(a.menu() for a in win.menuBar().actions() if a.text() == menu_text)
    action = next(a for a in menu.actions() if a.text() == action_text)
    action.trigger()


def _window(qapp, prj: Project | None = None):  # noqa: ANN001, ANN202
    from plant_hsi.ui.main_window import MainWindow

    win = MainWindow()
    if prj is not None:
        win._project = prj
        win._refresh_resource_tree()
    return win


# ------------------------------------------------------------ menu feedback


@pytest.mark.parametrize(
    ("menu", "action", "keyword"),
    [
        ("&Segment", "&Save Mask", "双击"),
        ("&Segment", "&Extract ROIs", "双击"),
        ("&Segment", "E&xport label_map.csv…", "ROI"),
        ("&Model", "&Train Model", "光谱"),
        ("&Model", "&Build HTML Report", "模型"),
        ("&Model", "&Open Report", "报告"),
    ],
)
def test_menu_actions_explain_when_panel_unbound(
    qapp, menu: str, action: str, keyword: str
) -> None:  # noqa: ANN001
    win = _window(qapp)  # no project: every panel is disabled
    try:
        _trigger(win, menu, action)
        message = win.statusBar().currentMessage()
        assert keyword in message, f"no hint shown for {action!r}: {message!r}"
    finally:
        win.close()


# --------------------------------------------------------- tree double click


def test_data_actions_explain_without_project(qapp) -> None:  # noqa: ANN001
    from PySide6.QtWidgets import QMessageBox

    win = _window(qapp)  # no project open
    shown: list[str] = []
    original = QMessageBox.information
    try:
        QMessageBox.information = staticmethod(  # type: ignore[assignment]
            lambda *a, **k: shown.append(a[2] if len(a) > 2 else "")
        )
        for action in (
            "&Rename Selected…",
            "Edit &Wavelength Axis…",
            "&Properties…",
            "Show in File &Manager",
        ):
            _trigger(win, "&Data", action)
        assert len(shown) == 4, f"expected a hint for every action, got {shown}"
        assert all("Open Project" in text for text in shown)
    finally:
        QMessageBox.information = original  # type: ignore[assignment]
        win.close()


def test_double_click_spectra_loads_modeling_panel(qapp, tmp_path) -> None:  # noqa: ANN001
    prj = Project.create(tmp_path / "p", "spectra")
    try:
        _cube(prj, "leaf")
        _spectra_csv(prj, "roi_spectra", rows=6)
        win = _window(qapp, prj)
        item = _find(win.tree, "roi_spectra")
        assert item is not None

        win._open_dataset_for_item(item)
        qapp.processEvents()

        assert win.model_panel.table.rowCount() == 6
        header = win.model_panel.header.text()
        assert "6 条光谱" in header and "6 波段" in header
        assert "400.0" in header
        win.close()
    finally:
        prj.close()


def test_double_click_mask_shows_properties(qapp, tmp_path, monkeypatch) -> None:  # noqa: ANN001
    from plant_hsi.ui import main_window as mw

    prj = Project.create(tmp_path / "p", "mask")
    try:
        cube = _cube(prj, "leaf")
        _mask(prj, "leaf_mask", [cube.id])
        win = _window(qapp, prj)

        seen: list[str] = []
        monkeypatch.setattr(mw.QMessageBox, "exec", lambda self: seen.append(self.text()))
        win._open_dataset_for_item(_find(win.tree, "leaf_mask"))

        assert seen, "properties dialog was not shown"
        assert "类型：mask" in seen[0]
        win.close()
    finally:
        prj.close()


def test_double_click_report_opens_browser(qapp, tmp_path, monkeypatch) -> None:  # noqa: ANN001
    from plant_hsi.ui import main_window as mw

    prj = Project.create(tmp_path / "p", "proj")
    try:
        uri = "artifacts/reports/report.html"
        path = prj.root / uri
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("<html>ok</html>", encoding="utf-8")
        prj.add_artifact(ArtifactRef(id="", kind=ArtifactKind.REPORT, name="myreport", uri=uri))
        win = _window(qapp, prj)

        opened: list[str] = []
        monkeypatch.setattr(
            mw.QDesktopServices, "openUrl", staticmethod(lambda url: opened.append(url.toString()))
        )
        item = _find(win.tree, "myreport")
        assert item is not None
        win._open_dataset_for_item(item)

        assert opened and opened[0].endswith("report.html")
        win.close()
    finally:
        prj.close()


# ------------------------------------------------------------ new entrypoints


def test_predict_button_waits_for_a_trained_model(qapp, tmp_path) -> None:  # noqa: ANN001
    from plant_hsi.ui.model_panel import ModelingPanel

    prj = Project.create(tmp_path / "p", "predict")
    try:
        panel = ModelingPanel()
        panel.bind(prj, np.random.default_rng(1).random((6, N_BANDS)))
        assert not panel.btn_predict_csv.isEnabled(), "must wait until a model exists"
        panel.close()
    finally:
        prj.close()


def test_export_package_button_needs_patchset_but_not_torch(qapp, tmp_path, monkeypatch) -> None:  # noqa: ANN001
    from plant_hsi.ui import dl_panel as mod

    monkeypatch.setattr(mod, "_torch_status", lambda: (False, "No module named 'torch'"))
    prj = Project.create(tmp_path / "p", "dlpkg")
    try:
        cube = _cube(prj, "leaf")
        panel = mod.DeepLearningPanel()
        panel.bind(prj, cube)
        assert not panel.btn_export_pkg.isEnabled(), "needs a patch set first"

        panel._patch_art = ArtifactRef(
            id="patch", kind=ArtifactKind.OTHER, name="patch", uri="runs/patch"
        )
        panel._sync_actions()
        assert panel.btn_export_pkg.isEnabled(), "JSON export must work without torch"
        assert not panel.btn_train.isEnabled(), "training still needs torch"
        panel.close()
    finally:
        prj.close()
