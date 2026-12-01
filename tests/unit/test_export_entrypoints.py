"""Data → Export mask/export spectra menu entries call the registered steps."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("zarr")

from plant_hsi.core.artifact import ArtifactKind, ArtifactRef  # noqa: E402
from plant_hsi.core.project import Project  # noqa: E402
from plant_hsi.io.spec import DatasetSpec, write_zarr  # noqa: E402

N_BANDS = 6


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


def _mask(prj: Project, name: str, parents: list[str], *, labels: bool = False) -> ArtifactRef:
    """Write a mask as a zarr directory (matching ``segment.threshold`` output)."""
    import zarr

    dtype = "int32" if labels else "uint8"
    arr = np.zeros((4, 5), dtype=np.int32 if labels else np.uint8)
    zarr_path = prj.root / "runs" / f"{name}.zarr"
    zarr.open_array(str(zarr_path), mode="w", shape=arr.shape, dtype=dtype, chunks=(2, 2))[:] = arr
    return prj.add_artifact(
        ArtifactRef(
            id="",
            kind=ArtifactKind.MASK,
            name=name,
            uri=f"runs/{name}.zarr",
            parents=list(parents),
            metadata={"format": "label_map" if labels else "binary_mask"},
        )
    )


def _spectra_csv(prj: Project, name: str, rows: int = 4) -> ArtifactRef:
    uri = f"artifacts/spectra/{name}.csv"
    path = prj.root / uri
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [f"mean_{400 + i * 10:.1f}nm" for i in range(N_BANDS)]
    frame = pd.DataFrame(
        {column: np.arange(rows, dtype=float) + i for i, column in enumerate(columns)}
    )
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


def _window(qapp, prj: Project | None = None):  # noqa: ANN001, ANN202
    from plant_hsi.ui.main_window import MainWindow

    win = MainWindow()
    if prj is not None:
        win._project = prj
        win._refresh_resource_tree()
    return win


def _trigger(win, menu_text: str, action_text: str) -> None:  # noqa: ANN001
    menu = next(a.menu() for a in win.menuBar().actions() if a.text() == menu_text)
    action = next(a for a in menu.actions() if a.text() == action_text)
    action.trigger()


# ------------------------------------------------------------------ helpers


@pytest.fixture(autouse=True)
def _no_modal_dialogs(monkeypatch):  # noqa: ANN001, ANN202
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


# ------------------------------------------------------------------ tests


def test_export_mask_geotiff_registers_run_and_artifact(qapp, tmp_path) -> None:  # noqa: ANN001
    prj = Project.create(tmp_path / "p", "mask_export")
    try:
        cube = _cube(prj, "leaf")
        mask = _mask(prj, "leaf_mask", [cube.id])
        prj.save()

        win = _window(qapp, prj)
        item = _find(win.tree, "leaf_mask")
        item.setSelected(True)
        win._on_export_mask_geotiff()

        # One export.geotiff run must be recorded.
        runs = [r for r in prj.list_runs() if r.step == "export.geotiff"]
        assert len(runs) == 1, "export.geotiff run not recorded"

        # One new artifact of kind OTHER (the .tif).
        exported = [
            a
            for a in prj.list_artifacts()
            if a.kind == ArtifactKind.OTHER and a.parents == [mask.id]
        ]
        assert len(exported) == 1
        out = Path(exported[0].resolve(prj.root))
        assert out.exists() and out.suffix == ".tif"
        assert (out.stat().st_size or 0) > 0
        win.close()
    finally:
        prj.close()


def test_export_spectra_csv_registers_run_and_artifact(qapp, tmp_path) -> None:  # noqa: ANN001
    prj = Project.create(tmp_path / "p", "csv_export")
    try:
        spec = _spectra_csv(prj, "roi_spectra", rows=4)
        prj.save()

        win = _window(qapp, prj)
        item = _find(win.tree, "roi_spectra")
        item.setSelected(True)
        win._on_export_spectra_csv()

        runs = [r for r in prj.list_runs() if r.step == "export.csv"]
        assert len(runs) == 1
        exported = [
            a
            for a in prj.list_artifacts()
            if a.kind == ArtifactKind.OTHER and a.parents == [spec.id]
        ]
        assert len(exported) == 1
        out = Path(exported[0].resolve(prj.root))
        assert out.exists() and out.suffix == ".csv"
        frame = pd.read_csv(out, encoding="utf-8-sig")
        assert frame.shape == (4, N_BANDS), frame.shape
        win.close()
    finally:
        prj.close()


def test_export_mask_rejects_no_selection(qapp) -> None:  # noqa: ANN001
    win = _window(qapp)  # no project → should pop "open project" dialog
    try:
        seen: list[str] = []
        from plant_hsi.ui import main_window as mw

        original = mw.QMessageBox.information
        try:
            mw.QMessageBox.information = staticmethod(  # type: ignore[assignment]
                lambda *a, **k: seen.append(a[2] if len(a) > 2 else "")
            )
            _trigger(win, "&Data", "导出选中掩膜为 GeoTIFF…")
        finally:
            mw.QMessageBox.information = original  # type: ignore[assignment]
        assert len(seen) >= 1 and "Open Project" in seen[0]
        win.close()
    finally:
        pass


def test_export_mask_skips_non_mask_selection(qapp, tmp_path) -> None:  # noqa: ANN001
    prj = Project.create(tmp_path / "p", "skip")
    try:
        _cube(prj, "leaf")  # CUBE, not MASK
        win = _window(qapp, prj)
        item = _find(win.tree, "leaf")
        item.setSelected(True)
        seen: list[str] = []
        from plant_hsi.ui import main_window as mw

        original = mw.QMessageBox.information
        try:
            mw.QMessageBox.information = staticmethod(  # type: ignore[assignment]
                lambda *a, **k: seen.append(a[2] if len(a) > 2 else "")
            )
            win._on_export_mask_geotiff()
        finally:
            mw.QMessageBox.information = original  # type: ignore[assignment]
        assert any("mask" in text.lower() for text in seen), f"expected hint, got {seen}"
        win.close()
    finally:
        prj.close()
