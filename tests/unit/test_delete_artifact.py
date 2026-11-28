"""Deleting imported artifacts: project-level file removal + UI wiring."""

from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("zarr")

from plant_hsi.core.artifact import ArtifactKind, ArtifactRef  # noqa: E402
from plant_hsi.core.project import Project  # noqa: E402
from plant_hsi.io.spec import DatasetSpec, write_zarr  # noqa: E402


def _project_with_cube(tmp_path) -> tuple[Project, ArtifactRef, ArtifactRef]:
    """Project with a RAW file plus its imported CUBE (parent → child)."""
    prj = Project.create(tmp_path / "prj", "delete-test")
    raw_path = prj.root / "datasets" / "scene.tif"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.write_bytes(b"fake-tiff-bytes")
    raw = prj.add_artifact(
        ArtifactRef(id="", kind=ArtifactKind.RAW, name="scene.tif", uri="datasets/scene.tif")
    )

    cube = np.random.default_rng(0).random((6, 7, 5), dtype=np.float32)
    spec = DatasetSpec(
        source_path="synthetic",
        format="mat",
        shape=cube.shape,
        wavelength_nm=list(np.linspace(400, 950, 5)),
    )
    write_zarr(cube, prj.root / "runs" / "scene.zarr", spec)
    art = prj.add_artifact(
        ArtifactRef(
            id="",
            kind=ArtifactKind.CUBE,
            name="scene",
            uri="runs/scene.zarr",
            parents=[raw.id],
        )
    )
    return prj, raw, art


def test_delete_cube_removes_files_and_row_but_keeps_source(tmp_path) -> None:
    prj, raw, cube_art = _project_with_cube(tmp_path)
    try:
        zarr_dir = cube_art.resolve(prj.root)
        assert zarr_dir.is_dir()

        deleted = prj.delete_artifact(cube_art.id)

        assert [a.id for a in deleted] == [cube_art.id]
        assert prj.get_artifact(cube_art.id) is None
        assert not zarr_dir.exists()
        # The source RAW file must survive: it is a different URI.
        assert prj.get_artifact(raw.id) is not None
        assert (prj.root / "datasets" / "scene.tif").exists()
    finally:
        prj.close()


def test_delete_without_cascade_refuses_removing_parent_in_use(tmp_path) -> None:
    prj, raw, cube_art = _project_with_cube(tmp_path)
    try:
        can, deps = prj.can_delete(raw.id)
        assert can is False
        assert [d.id for d in deps] == [cube_art.id]

        # Non-cascade delete must leave the dependent cube intact.
        deleted = prj.delete_artifact(raw.id, cascade=False)
        assert [a.id for a in deleted] == [raw.id]
        assert prj.get_artifact(cube_art.id) is not None
        assert cube_art.resolve(prj.root).is_dir()
    finally:
        prj.close()


def test_delete_with_cascade_removes_dependents(tmp_path) -> None:
    prj, raw, cube_art = _project_with_cube(tmp_path)
    try:
        deleted = prj.delete_artifact(raw.id, cascade=True)
        ids = {a.id for a in deleted}
        assert ids == {raw.id, cube_art.id}
        assert prj.get_artifact(raw.id) is None
        assert prj.get_artifact(cube_art.id) is None
        assert not (prj.root / "datasets" / "scene.tif").exists()
        assert not cube_art.resolve(prj.root).exists()
    finally:
        prj.close()


def test_delete_unknown_artifact_raises(tmp_path) -> None:
    prj = Project.create(tmp_path / "prj2", "delete-test2")
    try:
        with pytest.raises(ValueError):
            prj.delete_artifact("art_9999")
    finally:
        prj.close()


# --------------------------------------------------------------------- UI


@pytest.fixture(scope="module")
def qapp():  # noqa: ANN201
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_ui_delete_button_removes_cube_and_closes_tab(qapp, tmp_path, monkeypatch) -> None:  # noqa: ANN001
    from plant_hsi.ui.main_window import MainWindow

    prj, _, cube_art = _project_with_cube(tmp_path)
    window = MainWindow()
    try:
        window._project = prj
        window._refresh_resource_tree()
        datasets = window.tree.topLevelItem(0).child(0)
        item = datasets.child(0)
        window.tree.setCurrentItem(item)
        window._open_dataset_for_item(item)
        qapp.processEvents()
        assert window.tabs.count() == 1

        monkeypatch.setattr(window, "_confirm_delete", lambda *a: (True, False))
        window._on_delete_selected()
        qapp.processEvents()

        assert prj.get_artifact(cube_art.id) is None
        assert window.tabs.count() == 0
        assert window.tree.topLevelItem(0).child(0).childCount() == 0
    finally:
        window.close()
        prj.close()


def test_ui_delete_cancelled_keeps_artifact(qapp, tmp_path, monkeypatch) -> None:  # noqa: ANN001
    from plant_hsi.ui.main_window import MainWindow

    prj, _, cube_art = _project_with_cube(tmp_path)
    window = MainWindow()
    try:
        window._project = prj
        window._refresh_resource_tree()
        window.tree.setCurrentItem(window.tree.topLevelItem(0).child(0).child(0))

        monkeypatch.setattr(window, "_confirm_delete", lambda *a: (False, False))
        window._on_delete_selected()

        assert prj.get_artifact(cube_art.id) is not None
    finally:
        window.close()
        prj.close()


def test_open_failure_is_reported_not_silent(qapp, tmp_path, monkeypatch) -> None:  # noqa: ANN001
    """A broken Zarr must raise a dialog, not vanish inside the event loop."""
    from plant_hsi.ui import main_window as mw

    prj, _, cube_art = _project_with_cube(tmp_path)
    shown: list[str] = []

    def _record(*args, **kwargs):  # noqa: ANN002, ANN003
        shown.append(str(args[2]) if len(args) > 2 else "")

    monkeypatch.setattr(mw.QMessageBox, "critical", _record)
    monkeypatch.setattr(mw.QMessageBox, "warning", _record)
    monkeypatch.setattr(mw.QMessageBox, "information", _record)

    window = mw.MainWindow()
    try:
        window._project = prj
        window._refresh_resource_tree()
        import shutil

        shutil.rmtree(cube_art.resolve(prj.root))
        window._open_dataset_for_item(window.tree.topLevelItem(0).child(0).child(0))
        assert window.tabs.count() == 0
        assert shown, "missing Zarr should surface a dialog"
        assert "scene" in shown[0]
    finally:
        window.close()
        prj.close()
