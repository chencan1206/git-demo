"""Data → 导入模型产物… 与面板「载入已有模型…」的复用闭环。"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from plant_hsi.core.artifact import ArtifactKind, ArtifactRef  # noqa: E402
from plant_hsi.core.project import Project  # noqa: E402
from plant_hsi.modeling.persistence import save_bundle  # noqa: E402

N_BANDS = 6
COLUMNS = [f"mean_{400 + i * 10:.1f}nm" for i in range(N_BANDS)]


def _write_bundle(prj: Project, name: str) -> Path:
    from sklearn.ensemble import RandomForestClassifier

    rng = np.random.default_rng(0)
    x = rng.random((8, N_BANDS))
    y = np.array(["healthy", "diseased"] * 4)
    model = RandomForestClassifier(n_estimators=3, random_state=0).fit(x, y)
    path = prj.root / "external" / f"{name}.pkl"
    path.parent.mkdir(parents=True, exist_ok=True)
    save_bundle(
        path,
        model,
        task="classification",
        algorithm="rf",
        feature_names=COLUMNS,
        classes=["diseased", "healthy"],
        preprocess_chain=[],
    )
    return path


def _spectra(prj: Project, name: str) -> ArtifactRef:
    uri = f"artifacts/spectra/{name}.csv"
    path = prj.root / uri
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({c: np.arange(4, dtype=float) + i for i, c in enumerate(COLUMNS)}).to_csv(
        path, index=False, encoding="utf-8-sig"
    )
    return prj.add_artifact(ArtifactRef(id="", kind=ArtifactKind.SPECTRA, name=name, uri=uri))


def _window(qapp, prj: Project):  # noqa: ANN001, ANN202
    from plant_hsi.ui.main_window import MainWindow

    win = MainWindow()
    win._project = prj
    win._refresh_resource_tree()
    return win


@pytest.fixture(autouse=True)
def _no_modal_dialogs(monkeypatch):  # noqa: ANN001, ANN202
    from PySide6.QtWidgets import QMessageBox

    monkeypatch.setattr(QMessageBox, "exec", lambda self: 0)
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(lambda *a, **k: None))


def test_import_pkl_registers_model_and_binds_panel(qapp, tmp_path, monkeypatch) -> None:  # noqa: ANN001
    prj = Project.create(tmp_path / "p", "import_model")
    try:
        bundle_path = _write_bundle(prj, "remote_rf")
        from plant_hsi.ui import main_window as mw

        monkeypatch.setattr(
            mw.QFileDialog, "getOpenFileName", staticmethod(lambda *a, **k: (str(bundle_path), ""))
        )
        win = _window(qapp, prj)
        win._on_import_model()

        models = [a for a in prj.list_artifacts() if a.kind == ArtifactKind.MODEL]
        assert len(models) == 1, "MODEL artifact not registered"
        art = models[0]
        assert art.metadata.get("imported") is True
        assert art.metadata.get("algorithm") == "rf"
        assert Path(art.resolve(prj.root)).exists()

        assert win.model_panel.model_artifact is not None
        assert win.model_panel.model_artifact.id == art.id
        assert win.model_panel.btn_predict_csv.isEnabled()
        assert win.model_panel.btn_report.isEnabled()
        win.close()
    finally:
        prj.close()


def test_imported_model_can_predict(qapp, tmp_path, monkeypatch) -> None:  # noqa: ANN001
    prj = Project.create(tmp_path / "p", "import_predict")
    try:
        bundle_path = _write_bundle(prj, "remote_rf")
        from plant_hsi.ui import main_window as mw

        monkeypatch.setattr(
            mw.QFileDialog, "getOpenFileName", staticmethod(lambda *a, **k: (str(bundle_path), ""))
        )
        win = _window(qapp, prj)
        win._on_import_model()
        model = next(a for a in prj.list_artifacts() if a.kind == ArtifactKind.MODEL)
        spec = _spectra(prj, "roi_spectra")

        result = prj.run_step("ml.predict", [model, spec], params={})
        assert result.ok, result.run.error
        assert result.outputs and result.outputs[0].metadata.get("n_rows") == 4
        win.close()
    finally:
        prj.close()


def test_imported_model_can_report(qapp, tmp_path, monkeypatch) -> None:  # noqa: ANN001
    prj = Project.create(tmp_path / "p", "import_report")
    try:
        bundle_path = _write_bundle(prj, "remote_rf")
        from plant_hsi.ui import main_window as mw

        monkeypatch.setattr(
            mw.QFileDialog, "getOpenFileName", staticmethod(lambda *a, **k: (str(bundle_path), ""))
        )
        win = _window(qapp, prj)
        win._on_import_model()
        model = next(a for a in prj.list_artifacts() if a.kind == ArtifactKind.MODEL)

        result = prj.run_step("report.build", [model], params={})
        assert result.ok, result.run.error
        assert any(o.kind == ArtifactKind.REPORT for o in result.outputs)
        win.close()
    finally:
        prj.close()


def test_panel_load_existing_model_uses_project_model(qapp, tmp_path, monkeypatch) -> None:  # noqa: ANN001
    prj = Project.create(tmp_path / "p", "reuse_model")
    try:
        bundle_path = _write_bundle(prj, "remote_rf")
        from plant_hsi.ui import main_window as mw

        monkeypatch.setattr(
            mw.QFileDialog, "getOpenFileName", staticmethod(lambda *a, **k: (str(bundle_path), ""))
        )
        win = _window(qapp, prj)
        win._on_import_model()
        model = next(a for a in prj.list_artifacts() if a.kind == ArtifactKind.MODEL)

        panel = win.model_panel
        panel._spectra = np.zeros((2, N_BANDS), dtype=np.float32)
        panel._project = prj
        panel._model_art = None

        from PySide6.QtWidgets import QInputDialog

        monkeypatch.setattr(
            QInputDialog,
            "getItem",
            staticmethod(lambda *a, **k: (f"{model.name}  ({model.uri})", True)),
        )
        panel._on_use_existing_model()
        assert panel.model_artifact is not None
        assert panel.model_artifact.id == model.id
        win.close()
    finally:
        prj.close()


def test_dl_panel_accepts_existing_model(qapp, tmp_path) -> None:  # noqa: ANN001
    prj = Project.create(tmp_path / "p", "dl_reuse")
    try:
        art = prj.add_artifact(
            ArtifactRef(
                id="",
                kind=ArtifactKind.MODEL,
                name="dc2net_imported",
                uri="artifacts/imported/dc2net.pt",
                metadata={"algorithm": "DC2Net", "classes": ["a", "b"], "imported": True},
            )
        )
        win = _window(qapp, prj)
        assert win.dl_panel is not None
        win.dl_panel.set_model_artifact(art)
        assert win.dl_panel._model_art is not None
        assert win.dl_panel._model_art.id == art.id
        win.close()
    finally:
        prj.close()


def test_set_model_artifact_rejects_non_model(qapp) -> None:  # noqa: ANN001
    from plant_hsi.ui.model_panel import ModelingPanel

    panel = ModelingPanel()
    try:
        with pytest.raises(ValueError):
            panel.set_model_artifact(ArtifactRef(id="x", kind=ArtifactKind.CUBE, name="c", uri="c"))
    finally:
        panel.deleteLater()
