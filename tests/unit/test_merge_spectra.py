"""Merging spectra tables: row stacking, provenance, and clear failures."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from plant_hsi.core.artifact import ArtifactKind, ArtifactRef  # noqa: E402
from plant_hsi.core.project import Project  # noqa: E402


def _spectra(
    prj: Project,
    name: str,
    rows: int,
    bands: int,
    start: float = 400.0,
    step: float = 10.0,
    *,
    label: str | None = "healthy",
) -> ArtifactRef:
    uri = f"artifacts/spectra/{name}.csv"
    path = prj.root / uri
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [f"mean_{start + i * step:.1f}nm" for i in range(bands)]
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({c: rng.random(rows) for c in columns})
    frame.insert(0, "sample_id", [f"s{i}" for i in range(rows)])
    if label is not None:
        frame.insert(1, "label", [label] * rows)
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    return prj.add_artifact(
        ArtifactRef(id="", kind=ArtifactKind.SPECTRA, name=name, uri=uri)
    )


def test_merge_stacks_rows_and_keeps_provenance(tmp_path) -> None:  # noqa: ANN001
    prj = Project.create(tmp_path / "p", "merge")
    try:
        first = _spectra(prj, "day1", rows=3, bands=4, label="healthy")
        second = _spectra(prj, "day2", rows=2, bands=4, label="diseased")

        result = prj.run_step("spectra.merge", [first, second], params={})
        assert result.ok, result.run.error
        merged = result.outputs[0]
        assert merged.kind == ArtifactKind.SPECTRA
        assert set(merged.parents) == {first.id, second.id}

        frame = pd.read_csv(merged.resolve(prj.root), encoding="utf-8-sig")
        assert len(frame) == 5
        assert list(frame.columns[:3]) == ["source", "sample_id", "label"]
        assert frame["source"].tolist() == ["day1"] * 3 + ["day2"] * 2
        assert frame["sample_id"].tolist()[0] == "day1-s0"
        assert frame["label"].tolist() == ["healthy"] * 3 + ["diseased"] * 2
        assert merged.metadata["n_samples"] == 5
        assert merged.metadata["n_bands"] == 4
        assert len(merged.metadata["wavelength_nm"]) == 4
    finally:
        prj.close()


def test_merge_rejects_different_band_counts(tmp_path) -> None:  # noqa: ANN001
    prj = Project.create(tmp_path / "p", "bands")
    try:
        _spectra(prj, "four", rows=2, bands=4)
        _spectra(prj, "five", rows=2, bands=5)
        arts = [a for a in prj.list_artifacts() if a.kind == ArtifactKind.SPECTRA]

        result = prj.run_step("spectra.merge", arts, params={})
        assert not result.ok
        assert "波段" in (result.run.error or "")
    finally:
        prj.close()


def test_merge_rejects_mismatched_wavelength_axis(tmp_path) -> None:  # noqa: ANN001
    prj = Project.create(tmp_path / "p", "axis")
    try:
        _spectra(prj, "start400", rows=2, bands=3, start=400.0)
        _spectra(prj, "start500", rows=2, bands=3, start=500.0)
        arts = [a for a in prj.list_artifacts() if a.kind == ArtifactKind.SPECTRA]

        result = prj.run_step("spectra.merge", arts, params={})
        assert not result.ok
        assert "波长" in (result.run.error or "")
    finally:
        prj.close()


@pytest.fixture(autouse=True)
def _no_modal_dialogs(monkeypatch):  # noqa: ANN001, ANN202
    from PySide6.QtWidgets import QMessageBox

    monkeypatch.setattr(QMessageBox, "exec", lambda self: 0)
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(lambda *a, **k: None))


def _find(tree, name: str):  # noqa: ANN001, ANN202
    stack = [tree.topLevelItem(i) for i in range(tree.topLevelItemCount())]
    while stack:
        item = stack.pop()
        if item.text(0) == name:
            return item
        stack.extend(item.child(i) for i in range(item.childCount()))
    return None


def test_ui_merge_action_creates_artifact(qapp, tmp_path) -> None:  # noqa: ANN001
    from plant_hsi.ui.main_window import MainWindow

    prj = Project.create(tmp_path / "p", "ui")
    try:
        _spectra(prj, "day1", rows=3, bands=4)
        _spectra(prj, "day2", rows=2, bands=4)
        win = MainWindow()
        win._project = prj
        win._refresh_resource_tree()

        for name in ("day1", "day2"):
            item = _find(win.tree, name)
            assert item is not None
            item.setSelected(True)

        before = len([a for a in prj.list_artifacts() if a.kind == ArtifactKind.SPECTRA])
        win._on_merge_spectra()
        after = [a for a in prj.list_artifacts() if a.kind == ArtifactKind.SPECTRA]
        assert len(after) == before + 1
        assert any(a.name.startswith("merged_spectra_") for a in after)
        assert _find(win.tree, next(a.name for a in after if a.name.startswith("merged_")))
        win.close()
    finally:
        prj.close()
