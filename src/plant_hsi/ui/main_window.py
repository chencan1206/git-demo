"""Main window: project shell + data menu + dataset management + HSI view.

Stage 1 keeps it intentionally small — a QDockWidget on the left lists
artifacts, a QTabWidget in the centre holds HSI viewers, and a File/Data/Help
menu wire the common flows.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import QPoint, Qt, QUrl
from PySide6.QtGui import QAction, QDesktopServices, QKeySequence, QScreen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QDialog,
    QDockWidget,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QScrollArea,
    QSplitter,
    QStatusBar,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from plant_hsi import __version__
from plant_hsi.core.artifact import ArtifactKind, ArtifactRef
from plant_hsi.core.project import Project, ProjectError
from plant_hsi.io.import_pipeline import group_import_files, import_raw_file
from plant_hsi.ui.hsi_view import HsiImageView
from plant_hsi.ui.import_worker import ImportWorker
from plant_hsi.ui.model_panel import ModelingPanel
from plant_hsi.ui.preprocess_panel import PreprocessPanel
from plant_hsi.ui.segment_panel import SegmentPanel
from plant_hsi.ui.wavelength_dialog import WavelengthDialog

# Above this size the band-count probe would have to read a lot of the file
# just to fill in a preview label, so the dialog falls back to "auto".
_PROBE_MAX_BYTES = 512 << 20


def _probe_band_count(path: Path) -> int | None:
    """Cheaply read a cube's band count so the import dialog can preview it.

    Returns ``None`` when the format or file size makes the probe expensive or
    impossible; the import itself works out the band count either way.
    """
    if path.suffix.lower() not in {".tif", ".tiff", ".hdr", ".raw", ".bil", ".bsq"}:
        return None
    try:
        if path.stat().st_size > _PROBE_MAX_BYTES:
            return None
        from plant_hsi.io.spec import open_stream

        return int(open_stream(path).shape[2])
    except Exception:  # noqa: BLE001 — a preview hint must never block import
        return None


def _scrollable(widget: QWidget) -> QScrollArea:
    """给右侧面板加竖向滚动：窗口不够高时不再裁掉底部控件。"""
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setWidget(widget)
    return area


class MainWindow(QMainWindow):
    # Hard caps — never open a window larger than these, even on a 4K screen.
    _MAX_W = 1400
    _MAX_H = 900
    # Floor — smaller screens will get an 85 % clip of the usable area so that
    # the user can still drag/maximise manually, and tiny 1024×640 panels at
    # least keep all dock widgets accessible.
    _MIN_W = 1024
    _MIN_H = 640

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("PHS Studio — plant-hsi-studio")
        self._project: Project | None = None
        self._open_views: dict[str, HsiImageView] = {}  # artifact.id → view
        self._view_wl: dict[str, list[float] | None] = {}  # artifact.id → wavelengths
        self._bound_art_id: str | None = None  # cube currently driving the panels
        # Background import state (see _on_import_dataset).
        self._import_worker: ImportWorker | None = None
        self._import_progress: QProgressDialog | None = None
        self._import_wl: tuple[float, float] | None = None
        self._import_errors: list[str] = []
        self._import_cancelled = False

        self._apply_initial_geometry()

        self._build_menu()
        self._build_central()
        self._build_segment_dock()
        self.setStatusBar(QStatusBar())
        self._refresh_resource_tree()

    # ------------------------------------------------------------------ UI
    def closeEvent(self, event) -> None:  # noqa: ANN001, N802 — Qt override
        worker = self._import_worker
        if worker is not None and worker.isRunning():
            worker.request_cancel()
            if not worker.wait(3000):
                QMessageBox.information(
                    self, "正在导入", "正在停止导入，请等当前文件结束后再关闭窗口。"
                )
                event.ignore()
                return
        super().closeEvent(event)

    def _apply_initial_geometry(self) -> None:
        """Pick a sensible starting size that fits on the current screen.

        ``resize(1400, 900)`` used to be hard-coded, which spilled out past the
        right/bottom edge on 1366×768 laptops and left users with a window they
        couldn't drag back — exactly the complaint we got.
        """
        screen: QScreen | None = self.screen()
        if screen is None:
            # ``self.screen()`` only returns a real screen after show(); before
            # that fall back to the primary screen via the app instance.
            app = QApplication.instance()
            screen = app.primaryScreen() if app else None
        if screen is None:
            self.resize(self._MAX_W, self._MAX_H)
            return

        avail = screen.availableGeometry()  # excludes taskbar / dock
        w = min(int(avail.width() * 0.92), self._MAX_W)
        h = min(int(avail.height() * 0.92), self._MAX_H)
        w = max(w, self._MIN_W)
        h = max(h, self._MIN_H)

        self.resize(w, h)
        # Centre the window on the usable area so nothing falls off the edge.
        self.move(
            QPoint(
                avail.x() + (avail.width() - w) // 2,
                avail.y() + (avail.height() - h) // 2,
            )
        )
        # If the geometry is still larger than the available rectangle
        # (e.g. an ultra-small secondary monitor), clamp to the screen.
        if (w, h) > (avail.width(), avail.height()):
            self.setGeometry(avail)  # type: ignore[arg-type]

        self.setMinimumSize(self._MIN_W, self._MIN_H)

    # ------------------------------------------------------------------ UI
    def _build_menu(self) -> None:
        mb = self.menuBar()

        m_file = mb.addMenu("&File")
        a_new = QAction("&New Project…", self)
        a_new.setShortcut(QKeySequence(QKeySequence.StandardKey.New))
        a_new.triggered.connect(self._on_new)
        m_file.addAction(a_new)
        a_open = QAction("&Open Project…", self)
        a_open.setShortcut(QKeySequence(QKeySequence.StandardKey.Open))
        a_open.triggered.connect(self._on_open)
        m_file.addAction(a_open)
        a_save = QAction("&Save", self)
        a_save.setShortcut(QKeySequence(QKeySequence.StandardKey.Save))
        a_save.triggered.connect(self._on_save)
        m_file.addAction(a_save)
        a_export_png = QAction("Export Current View as &PNG…", self)
        a_export_png.setShortcut("Ctrl+E")
        a_export_png.triggered.connect(self._on_export_view_png)
        m_file.addAction(a_export_png)
        m_file.addSeparator()
        a_quit = QAction("&Quit", self)
        a_quit.setShortcut(QKeySequence(QKeySequence.StandardKey.Quit))
        a_quit.triggered.connect(self.close)
        m_file.addAction(a_quit)

        m_data = mb.addMenu("&Data")
        a_import = QAction("&Import RAW Dataset…", self)
        a_import.triggered.connect(self._on_import_dataset)
        m_data.addAction(a_import)
        a_open_view = QAction("&Open Selected Dataset", self)
        a_open_view.setShortcut("Ctrl+Shift+O")
        a_open_view.triggered.connect(self._open_selected_dataset)
        m_data.addAction(a_open_view)
        a_delete = QAction("&Delete Selected Dataset…", self)
        a_delete.setShortcut(QKeySequence.StandardKey.Delete)
        a_delete.setShortcutContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        a_delete.triggered.connect(self._on_delete_selected)
        m_data.addAction(a_delete)
        self._delete_action = a_delete
        m_data.addSeparator()
        a_rename = QAction("&Rename Selected…", self)
        a_rename.triggered.connect(self._on_rename_selected)
        m_data.addAction(a_rename)
        a_wl = QAction("Edit &Wavelength Axis…", self)
        a_wl.triggered.connect(self._on_edit_wavelength)
        m_data.addAction(a_wl)
        a_props = QAction("&Properties…", self)
        a_props.setShortcut("Alt+Return")
        a_props.triggered.connect(self._on_show_properties)
        m_data.addAction(a_props)
        a_reveal = QAction("Show in File &Manager", self)
        a_reveal.triggered.connect(self._on_reveal_selected)
        m_data.addAction(a_reveal)
        m_data.addSeparator()
        a_merge = QAction("&Merge Selected Spectra…", self)
        a_merge.setToolTip("把选中的多个光谱表拼成一个，用于合并训练")
        a_merge.triggered.connect(self._on_merge_spectra)
        m_data.addAction(a_merge)
        m_data.addSeparator()
        a_export_mask = QAction("导出选中掩膜为 GeoTIFF…", self)
        a_export_mask.setToolTip("把资源树中选中的掩膜（MASK）导出为 .tif，用于 GIS 或外部软件")
        a_export_mask.triggered.connect(self._on_export_mask_geotiff)
        m_data.addAction(a_export_mask)
        a_export_spectra = QAction("导出选中光谱为 CSV…", self)
        a_export_spectra.setToolTip("把资源树中选中的光谱表（SPECTRA）导出为 UTF-8 BOM CSV")
        a_export_spectra.triggered.connect(self._on_export_spectra_csv)
        m_data.addAction(a_export_spectra)
        m_data.addSeparator()
        a_import_model = QAction("导入模型产物…", self)
        a_import_model.setToolTip(
            "把外部训练的 .pkl / .pt 模型登记进项目，之后可在建模或深度学习面板直接复用"
        )
        a_import_model.triggered.connect(self._on_import_model)
        m_data.addAction(a_import_model)

        m_seg = mb.addMenu("&Segment")
        a_save_mask = QAction("&Save Mask", self)
        a_save_mask.setShortcut("Ctrl+M")
        a_save_mask.triggered.connect(
            lambda: self._forward_to_panel(
                self.seg_dock,
                self.seg_panel.btn_save_mask,
                "没有可保存的掩膜：先在左侧资源树双击一个数据集行打开影像，再算相似度。",
            )
        )
        m_seg.addAction(a_save_mask)
        a_extract = QAction("&Extract ROIs", self)
        a_extract.setShortcut("Ctrl+R")
        a_extract.triggered.connect(
            lambda: self._forward_to_panel(
                self.seg_dock,
                self.seg_panel.btn_extract,
                "还没有掩膜：先在左侧资源树双击一个数据集行打开影像，再算相似度并保存。",
            )
        )
        m_seg.addAction(a_extract)
        a_export = QAction("E&xport label_map.csv…", self)
        a_export.triggered.connect(
            lambda: self._forward_to_panel(
                self.seg_dock,
                self.seg_panel.btn_export,
                "还没有 ROI：先在分割面板里提取 ROI，才能导出 label_map.csv。",
            )
        )
        m_seg.addAction(a_export)

        m_model = mb.addMenu("&Model")
        a_train = QAction("&Train Model", self)
        a_train.setShortcut("Ctrl+T")
        a_train.triggered.connect(
            lambda: self._forward_to_panel(
                self.model_dock,
                self.model_panel.btn_train,
                "还没有光谱：先在分割面板里提取 ROI，或双击项目里已保存的光谱表。",
            )
        )
        m_model.addAction(a_train)
        a_report = QAction("&Build HTML Report", self)
        a_report.setShortcut("Ctrl+Shift+R")
        a_report.triggered.connect(
            lambda: self._forward_to_panel(
                self.model_dock,
                self.model_panel.btn_report,
                "还没有训练好的模型：先训练模型，才能生成报告。",
            )
        )
        m_model.addAction(a_report)
        a_open_report = QAction("&Open Report", self)
        a_open_report.triggered.connect(
            lambda: self._forward_to_panel(
                self.model_dock,
                self.model_panel.btn_open_report,
                "还没有生成报告：先训练模型并点「生成报告」。",
            )
        )
        m_model.addAction(a_open_report)

        # View 菜单 —— 关键：把所有 dock 面板的 toggleAction 挂进来，
        # 用户一旦点了面板上的关闭按钮，还能从这里点一下把它再打开。
        self.m_view = mb.addMenu("&View")
        self._dock_actions: dict[str, QAction] = {}

        m_help = mb.addMenu("&Help")
        a_guide = QAction("User &Guide (online)", self)
        a_guide.setShortcut(QKeySequence.StandardKey.HelpContents)
        a_guide.triggered.connect(
            lambda: QDesktopServices.openUrl(
                QUrl("https://github.com/chencan1206/git-demo/blob/main/docs/user-guide.md")
            )
        )
        m_help.addAction(a_guide)
        a_about = QAction("&About", self)
        a_about.triggered.connect(
            lambda: QMessageBox.information(self, "About", f"PHS Studio {__version__}")
        )
        m_help.addAction(a_about)

    def _build_central(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)

        # Resource tree on top, image tabs below. A splitter lets the user drag
        # the divider so a long artifact list or a tall image can take the
        # space it needs instead of a fixed 1:2 ratio.
        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(7)
        layout.addWidget(splitter)

        tree_host = QWidget()
        tree_layout = QVBoxLayout(tree_host)
        tree_layout.setContentsMargins(0, 0, 0, 0)
        tree_layout.setSpacing(2)

        bar = QHBoxLayout()
        bar.setContentsMargins(4, 4, 4, 0)
        self.btn_open_sel = QPushButton("打开影像")
        self.btn_open_sel.setToolTip("打开选中的数据集（等同于双击左侧行）")
        self.btn_open_sel.clicked.connect(self._open_selected_dataset)
        self.btn_delete_sel = QPushButton("删除数据…")
        self.btn_delete_sel.setToolTip("删除选中的数据集及其文件；有下游产物时会先询问")
        self.btn_delete_sel.clicked.connect(self._on_delete_selected)
        bar.addWidget(self.btn_open_sel)
        bar.addWidget(self.btn_delete_sel)
        bar.addStretch(1)
        tree_layout.addLayout(bar)

        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Resource", "Kind", "Size"])
        self.tree.setRootIsDecorated(True)
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.tree.itemDoubleClicked.connect(lambda i, _: self._open_dataset_for_item(i))
        self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._on_tree_context_menu)
        self.tree.setMinimumHeight(80)
        tree_layout.addWidget(self.tree)
        splitter.addWidget(tree_host)

        self.tabs = QTabWidget()
        self.tabs.setTabsClosable(True)
        self.tabs.tabCloseRequested.connect(self._close_tab)
        self.tabs.currentChanged.connect(self._on_tab_changed)
        self.tabs.setMinimumHeight(200)
        splitter.addWidget(self.tabs)

        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([260, 540])  # start near the old 1:2 look
        self.main_splitter = splitter

    def _forward_to_panel(
        self, dock: QDockWidget, button: QPushButton, hint: str
    ) -> None:
        """Run a panel button from a menu item, explaining when it is not ready.

        Qt quietly ignores ``click()`` on a disabled button, so without this
        guard the Segment/Model menu entries look dead whenever the panel has
        nothing bound yet.
        """
        dock.raise_()
        if button.isEnabled():
            button.click()
        else:
            self.statusBar().showMessage(hint, 8000)

    def _register_dock(self, dock: QDockWidget, key: str) -> None:
        """挂到 View 菜单 + 记住它的切换动作。

        QDockWidget.toggleViewAction() 是 Qt 自带的、自动在
        显示/隐藏之间切换的 QAction——把它挂到菜单里，用户点菜单就等价于
        点一下 dock 自己的关闭按钮（再点一次就再打开）。
        """
        action = dock.toggleViewAction()
        action.setText(dock.windowTitle())
        self.m_view.addAction(action)
        self._dock_actions[key] = action

    def _build_segment_dock(self) -> None:
        self.seg_panel = SegmentPanel(self)
        self.seg_panel.artifacts_created.connect(self._refresh_resource_tree)
        self.seg_panel.message.connect(self._show_status)
        dock = QDockWidget("分割 / Segmentation", self)
        dock.setObjectName("segmentation_dock")
        dock.setWidget(_scrollable(self.seg_panel))
        dock.setMinimumWidth(280)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
        self._register_dock(dock, "segment")
        self.seg_dock = dock

        self.preprocess_panel = PreprocessPanel(self)
        self.preprocess_panel.artifacts_created.connect(self._refresh_resource_tree)
        self.preprocess_panel.message.connect(self._show_status)
        self.seg_panel.spectra_changed.connect(self._on_spectra_ready)
        dock2 = QDockWidget("光谱预处理 / Preprocessing", self)
        dock2.setObjectName("preprocess_dock")
        dock2.setWidget(_scrollable(self.preprocess_panel))
        dock2.setMinimumWidth(280)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock2)
        self._register_dock(dock2, "preprocess")
        self.preprocess_dock = dock2

        self.model_panel = ModelingPanel(self)
        self.model_panel.message.connect(self._show_status)
        self.model_panel.artifacts_created.connect(self._refresh_resource_tree)
        self.model_panel.set_preprocess_chain_provider(lambda: self.preprocess_panel.chain)
        dock3 = QDockWidget("建模与报告 / Modeling", self)
        dock3.setObjectName("modeling_dock")
        dock3.setWidget(_scrollable(self.model_panel))
        dock3.setMinimumWidth(280)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock3)
        self._register_dock(dock3, "model")
        self.model_dock = dock3

        self.dl_panel: Any = None
        try:
            from plant_hsi.ui.dl_panel import DeepLearningPanel
        except ImportError:  # PyTorch is an optional dependency
            pass
        else:
            self.dl_panel = DeepLearningPanel(self)
            self.dl_panel.message.connect(self._show_status)
            self.dl_panel.artifacts_created.connect(self._refresh_resource_tree)
            dock4 = QDockWidget("深度学习 / DC²Net", self)
            dock4.setObjectName("dl_dock")
            dock4.setWidget(_scrollable(self.dl_panel))
            dock4.setMinimumWidth(280)
            self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock4)
            self._register_dock(dock4, "dl")
            self.dl_dock = dock4

        # Four docks stacked vertically leave each one ~100 px tall, which makes
        # the panels unusable (buttons clipped, controls overlapping). Tabify
        # them instead: one full-height panel at a time, switched by tab.
        # They can still be torn off or re-docked by dragging the tab.
        self.tabifyDockWidget(self.seg_dock, self.preprocess_dock)
        self.tabifyDockWidget(self.preprocess_dock, self.model_dock)
        if self.dl_panel is not None:
            self.tabifyDockWidget(self.model_dock, self.dl_dock)
        self.seg_dock.raise_()  # segmentation is the first step of the workflow
        self.setTabPosition(
            Qt.DockWidgetArea.RightDockWidgetArea, QTabWidget.TabPosition.North
        )

    def _on_spectra_ready(self, spectra: object, wavelength: object) -> None:
        """Bind the preprocessing and modeling panels to fresh ROI spectra."""
        if spectra is None:
            self.preprocess_panel.unbind()
            self.model_panel.unbind()
            return
        wl = [float(v) for v in wavelength] if isinstance(wavelength, list) else None
        arr = np.asarray(spectra)
        source = "roi"
        parents: list[str] = []
        if self._project is not None and self._bound_art_id is not None:
            cube_art = self._project.get_artifact(self._bound_art_id)
            if cube_art is not None:
                source = cube_art.name
                parents = [cube_art.id]
        self.preprocess_panel.set_context(self._project, source, parents)
        self.preprocess_panel.bind(arr, wl)
        # Fresh spectra mean the next step is preprocessing/modeling — bring
        # that tab forward so the user isn't left staring at a disabled panel.
        self.preprocess_dock.raise_()
        if self._project is not None:
            self.model_panel.bind(self._project, arr, wl)
        else:
            self.model_panel.unbind()

    def _show_status(self, text: str) -> None:
        self.statusBar().showMessage(text, 8000)

    # ---------------------------------------------------------- slots
    def _on_new(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "New project folder", str(Path.home()), "")
        if not path:
            return
        try:
            self._project = Project.create(Path(path), Path(path).name)
        except ProjectError as exc:
            QMessageBox.critical(self, "New project failed", str(exc))
            return
        self._reset_views()
        self._refresh_resource_tree()
        self.statusBar().showMessage(f"Created: {self._project.root}")

    def _on_open(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Open project", str(Path.home()))
        if not path:
            return
        try:
            self._project = Project.open(Path(path))
        except ProjectError as exc:
            QMessageBox.critical(self, "Open project failed", str(exc))
            return
        self._reset_views()
        self._refresh_resource_tree()
        self.statusBar().showMessage(f"Opened: {self._project.root}")

    def _on_save(self) -> None:
        if self._project is None:
            QMessageBox.warning(self, "Save", "No project is open.")
            return
        self._project.save()
        self.statusBar().showMessage(f"Saved: {self._project.root}")

    def _on_import_dataset(self) -> None:
        if self._project is None:
            QMessageBox.warning(self, "Import", "Open a project first.")
            return
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Select hyperspectral files",
            str(Path.home()),
            "HSI (*.mat *.hdr *.raw *.bil *.bsq *.tif *.tiff);;All (*)",
        )
        if not files:
            return

        # ENVI is a header + data pair. Collapse a selection containing both
        # into one import, and pull in the companion the user did not select.
        groups = group_import_files([Path(f) for f in files])
        if not groups:
            return

        wl_params: dict[str, Any] = {}
        dialog = WavelengthDialog(
            self,
            band_count=_probe_band_count(groups[0][0]),
            file_count=len(groups),
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        wl = dialog.values()
        if wl is not None:
            wl_params = {"wavelength_start_nm": wl[0], "wavelength_step_nm": wl[1]}

        progress = QProgressDialog("正在导入数据…", "取消", 0, len(groups), self)
        progress.setWindowTitle("导入数据")
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)
        progress.setValue(0)
        progress.setAutoClose(False)
        progress.setAutoReset(False)
        progress.show()

        worker = ImportWorker(self._project.root, groups, wl_params, self)
        self._import_worker = worker
        self._import_progress = progress
        self._import_wl = wl
        self._import_errors = []
        self._import_cancelled = False

        worker.progress.connect(self._on_import_progress)
        worker.file_failed.connect(
            lambda path, msg: self._import_errors.append(f"{path}: {msg}")
        )
        worker.completed.connect(self._on_import_finished)
        progress.canceled.connect(self._on_import_cancel)
        worker.start()

    def _on_import_progress(self, done: int, total: int, name: str) -> None:
        if self._import_progress is None:
            return
        self._import_progress.setMaximum(total)
        self._import_progress.setValue(done)
        self._import_progress.setLabelText(f"正在导入 {name}（{done}/{total}）")

    def _on_import_cancel(self) -> None:
        self._import_cancelled = True
        if self._import_progress is not None:
            self._import_progress.setLabelText("正在停止…")
            self._import_progress.setCancelButton(None)
        if self._import_worker is not None:
            self._import_worker.request_cancel()

    def _on_import_finished(self, imported: int) -> None:
        worker = self._import_worker
        if worker is not None:
            worker.wait(5000)
            worker.deleteLater()
        self._import_worker = None
        if self._import_progress is not None:
            self._import_progress.close()
            self._import_progress.deleteLater()
            self._import_progress = None
        if self._project is not None:
            # The worker wrote through its own SQLite connection; re-derive the
            # ID counters so subsequent artifacts cannot collide with its IDs.
            self._project.resync_counters()
        self._refresh_resource_tree()

        if self._import_cancelled:
            message = f"已取消；已导入 {imported} 个数据集。"
        else:
            message = f"已导入 {imported} 个数据集。"
        if self._import_wl is not None:
            message += (
                f" 波长：起始 {self._import_wl[0]:g} nm，步长 {self._import_wl[1]:g} nm。"
            )
        if self._import_errors:
            message += f" {len(self._import_errors)} 个文件失败。"
            QMessageBox.warning(
                self, "部分文件导入失败", "\n".join(self._import_errors[:12])
            )
        self.statusBar().showMessage(message)
        self._import_wl = None
        self._import_errors = []

    def _import_one_file(
        self,
        src: Path,
        wl_params: dict[str, Any] | None = None,
        companions: list[Path] | None = None,
    ) -> int:
        """Import a single file synchronously (used by tests / scripts).

        Returns 1 if a new CUBE artifact was produced, 0 if the file was
        already imported (hash match).
        """
        assert self._project is not None
        return import_raw_file(self._project, src, companions or [], wl_params)

    def _open_selected_dataset(self) -> None:
        items = self.tree.selectedItems()
        if not items:
            QMessageBox.information(self, "Open", "Select a dataset artifact first.")
            return
        self._open_dataset_for_item(items[0])

    def _artifact_id_for_item(self, item: QTreeWidgetItem) -> str | None:
        """Return the artifact id stored on a row, or on its nearest ancestor."""
        art_id = item.data(0, Qt.ItemDataRole.UserRole)
        parent = item.parent()
        while not art_id and parent is not None:
            art_id = parent.data(0, Qt.ItemDataRole.UserRole)
            parent = parent.parent()
        return art_id or None

    def _open_dataset_for_item(self, item: QTreeWidgetItem) -> None:
        # Any exception raised here would otherwise die silently inside the Qt
        # event loop of a windowed (console-less) build — the user just sees
        # "double click does nothing". Surface it as a dialog instead.
        try:
            self._open_dataset_impl(item)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(
                self,
                "打开失败",
                f"{item.text(0)}\n\n{type(exc).__name__}: {exc}",
            )

    def _open_dataset_impl(self, item: QTreeWidgetItem) -> None:
        if self._project is None:
            QMessageBox.information(self, "需要项目", "请先用 File → Open Project… 打开一个项目。")
            return
        art_id = self._artifact_id_for_item(item)
        if not art_id:
            QMessageBox.information(self, "Open", "Not a dataset row.")
            return
        art = self._project.get_artifact(art_id)
        if art is None:
            return

        if art.kind == ArtifactKind.CUBE:
            self._open_cube_impl(art)
        elif art.kind == ArtifactKind.SPECTRA:
            self._open_spectra_artifact(art)
        elif art.kind == ArtifactKind.REPORT:
            self._open_report_artifact(art)
        else:
            # Masks, models and other artifacts have no viewer; show what they
            # are instead of the misleading "can't load Zarr" error.
            self._show_artifact_properties(art_id, art)

    def _open_cube_impl(self, art: ArtifactRef) -> None:
        if art.id in self._open_views:
            self.tabs.setCurrentWidget(self._open_views[art.id])
            return
        cube, wl = self._load_cube_for(art)
        if cube is None:
            QMessageBox.warning(
                self, "Open", f"Can't load Zarr at {art.resolve(self._project.root)}"
            )
            return
        view = HsiImageView(cube, wavelength_nm=wl)
        self._open_views[art.id] = view
        self._view_wl[art.id] = wl
        self.tabs.addTab(view, art.name)
        self.tabs.setCurrentWidget(view)
        self._bind_panel(view)
        self.statusBar().showMessage(f"Viewing {art.name}  ({cube.shape})")

    def _open_spectra_artifact(self, art: ArtifactRef) -> None:
        """Load a saved SPECTRA table back into the modeling panel.

        Without this, spectra produced before a restart could only be re-derived
        by re-running segmentation.
        """
        import re

        import pandas as pd

        assert self._project is not None
        path = art.resolve(self._project.root)
        if not path.exists():
            QMessageBox.warning(self, "打开光谱", f"文件不存在：{path}")
            return
        try:
            # utf-8-sig: files written by our own exporters carry a BOM so
            # Excel shows Chinese correctly, and the BOM would end up in the
            # first column name otherwise.
            frame = pd.read_csv(path, encoding="utf-8-sig")
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "打开光谱", f"{type(exc).__name__}: {exc}")
            return

        wl_cols: list[tuple[str, float]] = []
        for column in frame.columns:
            match = re.fullmatch(
                r"(?:mean_)?([0-9]+(?:\.[0-9]+)?)\s*nm", str(column).strip()
            )
            if match:
                wl_cols.append((column, float(match.group(1))))
        wl: list[float] | None
        if wl_cols:
            matrix = frame[[c for c, _ in wl_cols]].to_numpy(dtype=np.float32)
            wl = [value for _, value in wl_cols]
        else:
            band_cols = [c for c in frame.columns if re.fullmatch(r"b\d+", str(c).strip())]
            numeric = frame[band_cols] if band_cols else frame.select_dtypes(include="number")
            if numeric.shape[1] == 0:
                QMessageBox.warning(self, "打开光谱", "CSV 里没有可用的波段列。")
                return
            matrix = numeric.to_numpy(dtype=np.float32)
            wl = None

        label_col = next(
            (c for c in ("label", "class", "target") if c in frame.columns), None
        )
        labels = (
            frame[label_col].astype(str).tolist()
            if label_col is not None
            else [str(i + 1) for i in range(len(frame))]
        )
        self.model_panel.bind(self._project, matrix, wl)
        self.model_panel.set_labels(labels)
        self.model_dock.raise_()
        hint = f"（波长列：{wl[0]:.1f}–{wl[-1]:.1f} nm）" if wl else ""
        self.statusBar().showMessage(
            f"已载入光谱 {art.name}：{matrix.shape[0]} 条 × {matrix.shape[1]} 波段{hint}"
        )

    def _open_report_artifact(self, art: ArtifactRef) -> None:
        assert self._project is not None
        path = art.resolve(self._project.root)
        if not path.exists():
            QMessageBox.warning(self, "打开报告", f"文件不存在：{path}")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))
        self.statusBar().showMessage(f"已用浏览器打开 {path.name}")

    def _on_tab_changed(self, _: int) -> None:
        self._bind_panel(self.tabs.currentWidget())

    # ------------------------------------------------------------- deletion
    def _on_tree_context_menu(self, pos: QPoint) -> None:
        item = self.tree.itemAt(pos)
        if item is None:
            return
        self.tree.setCurrentItem(item)
        art_id = self._artifact_id_for_item(item)
        menu = QMenu(self)
        act_open = menu.addAction("打开影像")
        act_open.setEnabled(art_id is not None)
        act_delete = menu.addAction("删除数据…")
        act_delete.setEnabled(art_id is not None)
        menu.addSeparator()
        act_rename = menu.addAction("重命名…")
        act_rename.setEnabled(art_id is not None)
        act_wl = menu.addAction("修改波长…")
        act_wl.setEnabled(art_id is not None)
        act_props = menu.addAction("属性…")
        act_props.setEnabled(art_id is not None)
        act_reveal = menu.addAction("在文件管理器中显示")
        act_reveal.setEnabled(art_id is not None)
        chosen = menu.exec(self.tree.viewport().mapToGlobal(pos))
        if chosen is act_open:
            self._open_dataset_for_item(item)
        elif chosen is act_delete and art_id is not None:
            self._delete_artifact(art_id)
        elif chosen is act_rename:
            self._on_rename_selected()
        elif chosen is act_wl:
            self._on_edit_wavelength()
        elif chosen is act_props:
            self._on_show_properties()
        elif chosen is act_reveal:
            self._on_reveal_selected()

    def _on_delete_selected(self) -> None:
        items = self.tree.selectedItems()
        if not items:
            QMessageBox.information(self, "删除数据", "先在左侧选中一个数据集。")
            return
        art_ids: list[str] = []
        for item in items:
            art_id = self._artifact_id_for_item(item)
            if art_id is not None and art_id not in art_ids:
                art_ids.append(art_id)
        if not art_ids:
            QMessageBox.information(self, "删除数据", "选中的行不是可删除的产物。")
            return
        # Delete every selected artifact, not just the first row.
        for art_id in art_ids:
            self._delete_artifact(art_id)

    def _delete_artifact(self, art_id: str) -> None:
        """Confirm and delete one artifact, optionally with its dependents."""
        if self._project is None:
            QMessageBox.information(self, "需要项目", "请先用 File → Open Project… 打开一个项目。")
            return
        prj = self._project
        art = prj.get_artifact(art_id)
        if art is None:
            return
        can, deps = prj.can_delete(art_id)
        proceed, cascade = self._confirm_delete(art, can, deps)
        if not proceed:
            return

        try:
            deleted = prj.delete_artifact(art_id, cascade=cascade)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "删除失败", f"{type(exc).__name__}: {exc}")
            return

        gone = {a.id for a in deleted}
        for aid in list(self._open_views):
            if aid in gone:
                view = self._open_views.pop(aid)
                self._view_wl.pop(aid, None)
                idx = self.tabs.indexOf(view)
                if idx >= 0:
                    self.tabs.removeTab(idx)
                view.setParent(None)
                view.deleteLater()
        self._bind_panel(self.tabs.currentWidget())
        self._refresh_resource_tree()
        self.statusBar().showMessage(f"已删除 {len(deleted)} 个产物。")

    def _confirm_delete(
        self, art: ArtifactRef, can: bool, deps: list[ArtifactRef]
    ) -> tuple[bool, bool]:
        """Ask the user. Returns ``(proceed, cascade)``."""
        if can:
            box = QMessageBox(
                QMessageBox.Icon.Question,
                "删除数据",
                f"删除“{art.name}”？\n\n文件会从项目目录移除，无法撤销。",
                parent=self,
            )
            box.addButton("删除", QMessageBox.ButtonRole.DestructiveRole)
            cancel = box.addButton("取消", QMessageBox.ButtonRole.RejectRole)
            box.exec()
            return box.clickedButton() is not cancel, False

        names = "\n".join(f"· {d.name}（{d.kind.value}）" for d in deps[:10])
        more = f"\n… 另有 {len(deps) - 10} 个" if len(deps) > 10 else ""
        box = QMessageBox(
            QMessageBox.Icon.Warning,
            "删除数据",
            f"“{art.name}”还被 {len(deps)} 个下游产物使用：\n{names}{more}\n\n"
            "只能连同它们一起删除，否则下游会失去输入。",
            parent=self,
        )
        cascade_btn = box.addButton(
            f"删除全部 {len(deps) + 1} 个", QMessageBox.ButtonRole.DestructiveRole
        )
        box.addButton("取消", QMessageBox.ButtonRole.RejectRole)
        box.exec()
        return box.clickedButton() is cascade_btn, True

    # ------------------------------------------------- artifact inspection
    def _selected_artifact_id(self) -> str | None:
        items = self.tree.selectedItems()
        if not items:
            return None
        return self._artifact_id_for_item(items[0])

    def _on_merge_spectra(self) -> None:
        if self._project is None:
            QMessageBox.information(
                self, "合并光谱表", "请先用 File → Open Project… 打开一个项目。"
            )
            return
        selected: list[ArtifactRef] = []
        seen: set[str] = set()
        for item in self.tree.selectedItems():
            art_id = self._artifact_id_for_item(item)
            if not art_id or art_id in seen:
                continue
            art = self._project.get_artifact(art_id)
            if art is not None and art.kind == ArtifactKind.SPECTRA:
                seen.add(art_id)
                selected.append(art)
        if len(selected) < 2:
            QMessageBox.information(
                self,
                "合并光谱表",
                "请按住 Ctrl 或 Shift，在左侧资源树里选中至少 2 个光谱表"
                "（Kind 列为 spectra）。",
            )
            return
        try:
            result = self._project.run_step("spectra.merge", selected, params={})
            if not result.ok:
                raise RuntimeError(result.run.error or "合并失败")
            outputs = result.outputs
            if result.skipped:
                outputs = self._project.find_cached_outputs(
                    "spectra.merge", selected, params={}
                )
            merged = outputs[0] if outputs else None
            if merged is None:
                raise RuntimeError("合并未返回结果")
            self._refresh_resource_tree()
            meta = merged.metadata or {}
            self.statusBar().showMessage(f"已合并 {len(selected)} 个光谱表 → {merged.name}")
            QMessageBox.information(
                self,
                "合并完成",
                f"已生成 {merged.name}\n"
                f"{meta.get('n_samples', '?')} 条 × {meta.get('n_bands', '?')} 波段\n\n"
                "在资源树里双击它即可载入建模面板。",
            )
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "合并失败", str(exc))

    def _on_import_model(self) -> None:
        """Register an externally trained ``.pkl`` / ``.pt`` model in the project.

        Closes the remote-training loop: export a package, train on a GPU box,
        then bring ``bundle.pt`` back here instead of retraining locally.
        """
        if self._project is None:
            QMessageBox.information(
                self, "导入模型", "请先用 File → Open Project… 打开一个项目。"
            )
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "导入模型产物", str(Path.home()), "模型文件 (*.pkl *.pt)"
        )
        if not path:
            return
        src = Path(path)
        suffix = src.suffix.lower()
        # .pkl (joblib) and .pt (torch.load) can execute arbitrary code while
        # deserialising. Make the trust boundary explicit before loading.
        answer = QMessageBox.warning(
            self,
            "导入模型的安全提示",
            "模型文件在加载时可能执行其中的代码。\n"
            "请只导入你自己训练或完全可信来源的 .pkl / .pt 文件。\n\n是否继续？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer in (
            QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.No,
        ):
            return
        try:
            if suffix == ".pkl":
                from plant_hsi.modeling.persistence import load_bundle

                bundle = load_bundle(src)
                task = str(bundle.get("task", "classification"))
                algorithm = str(bundle.get("algorithm", ""))
                feature_names = list(bundle.get("feature_names") or [])
                classes = [str(c) for c in (bundle.get("classes") or [])]
                card = {
                    "model_id": f"mdl_imported_{src.stem}",
                    "name": src.stem,
                    "task": task,
                    "algorithm": algorithm,
                    "seed": 0,
                    "params": {},
                    "split": {},
                    "cv": [],
                    "metrics": {},
                    "feature_names": feature_names,
                    "classes": classes,
                    "preprocess_chain": bundle.get("preprocess_chain") or [],
                    "n_train": "",
                    "n_test": "",
                    "env": {},
                }
                meta: dict[str, Any] = {
                    "task": task,
                    "algorithm": algorithm,
                    "seed": 0,
                    "classes": classes,
                    "feature_names": feature_names,
                    "card": card,
                    "imported": True,
                }
                target_panel = self.model_panel
            elif suffix == ".pt":
                from plant_hsi.dl.bundle import load_bundle as load_dl_bundle

                bundle = load_dl_bundle(src)
                card = dict(bundle.get("card") or {})
                classes = [str(c) for c in (bundle.get("classes") or [])]
                card.setdefault("classes", classes)
                card.setdefault("task", "classification")
                card.setdefault("algorithm", "DC2Net")
                meta = {
                    "task": "classification",
                    "algorithm": "DC2Net",
                    "seed": 0,
                    "classes": classes,
                    "card": card,
                    "imported": True,
                    "patch_size": card.get("patch_size"),
                    "band_indices": card.get("band_indices"),
                    "wavelength_nm": card.get("wavelength_nm"),
                    "band_mean": bundle.get("band_mean"),
                    "band_std": bundle.get("band_std"),
                    "n_parameters": bundle.get("n_parameters"),
                }
                target_panel = self.dl_panel
            else:
                raise ValueError(f"不支持的模型格式：{src.suffix}（只接受 .pkl / .pt）")

            import shutil

            prj = self._project
            dest_dir = prj.root / "artifacts" / "imported"
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest = dest_dir / src.name
            if dest.exists():
                dest = dest_dir / f"{src.stem}_{prj.new_artifact_id()}{src.suffix}"
            shutil.copy2(src, dest)
            art = prj.add_artifact(
                ArtifactRef(
                    id="",
                    kind=ArtifactKind.MODEL,
                    name=dest.stem,
                    uri=str(dest.relative_to(prj.root)).replace("\\", "/"),
                    metadata=meta,
                )
            )
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "导入失败", f"{type(exc).__name__}: {exc}")
            return

        self._refresh_resource_tree()
        if target_panel is None:
            self.statusBar().showMessage(
                f"已导入模型 {art.name}；安装 PyTorch 后可在深度学习面板复用。"
            )
        elif target_panel is self.model_panel:
            target_panel.set_model_artifact(art, project=prj)
            self.statusBar().showMessage(f"已导入模型 {art.name}，可直接用于预测/报告。")
        else:
            target_panel.set_model_artifact(art)
            self.statusBar().showMessage(f"已导入模型 {art.name}，可直接用于全图推理。")

    def _selected_artifacts_of_kind(self, kind: ArtifactKind) -> list[ArtifactRef]:
        assert self._project is not None
        seen: set[str] = set()
        out: list[ArtifactRef] = []
        for item in self.tree.selectedItems():
            art_id = self._artifact_id_for_item(item)
            if not art_id or art_id in seen:
                continue
            art = self._project.get_artifact(art_id)
            if art is not None and art.kind == kind:
                seen.add(art_id)
                out.append(art)
        return out

    def _on_export_mask_geotiff(self) -> None:
        if self._project is None:
            QMessageBox.information(
                self, "导出 GeoTIFF", "请先用 File → Open Project… 打开一个项目。"
            )
            return
        masks = self._selected_artifacts_of_kind(ArtifactKind.MASK)
        if not masks:
            QMessageBox.information(
                self,
                "导出 GeoTIFF",
                "请在左侧资源树里选中至少一个掩膜（Kind 列为 mask）。",
            )
            return
        exported: list[Path] = []
        errors: list[tuple[str, str]] = []
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            for mask in masks:
                try:
                    result = self._project.run_step(
                        "export.geotiff", [mask], params={"dtype": "uint16"}
                    )
                    if not result.ok:
                        raise RuntimeError(result.run.error or "export.geotiff failed")
                    outputs = result.outputs
                    if result.skipped:
                        outputs = self._project.find_cached_outputs(
                            "export.geotiff", [mask], params={"dtype": "uint16"}
                        )
                    if outputs:
                        exported.append(outputs[0].resolve(self._project.root))
                except Exception as exc:  # noqa: BLE001
                    errors.append((mask.name, str(exc)))
        finally:
            QApplication.restoreOverrideCursor()
        self._refresh_resource_tree()
        if errors:
            QMessageBox.warning(
                self,
                "导出完成（有错误）",
                f"成功 {len(exported)} 个，失败 {len(errors)} 个。\n\n"
                + "\n".join(f"• {n}: {e}" for n, e in errors[:5]),
            )
        elif exported:
            self.statusBar().showMessage(
                f"已通过 export.geotiff 导出 {len(exported)} 个掩膜"
            )

    def _on_export_spectra_csv(self) -> None:
        if self._project is None:
            QMessageBox.information(
                self, "导出 CSV", "请先用 File → Open Project… 打开一个项目。"
            )
            return
        specs = self._selected_artifacts_of_kind(ArtifactKind.SPECTRA)
        if not specs:
            QMessageBox.information(
                self,
                "导出 CSV",
                "请在左侧资源树里选中至少一个光谱表（Kind 列为 spectra）。",
            )
            return
        exported: list[Path] = []
        errors: list[tuple[str, str]] = []
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            for spec in specs:
                try:
                    result = self._project.run_step("export.csv", [spec], params={})
                    if not result.ok:
                        raise RuntimeError(result.run.error or "export.csv failed")
                    outputs = result.outputs
                    if result.skipped:
                        outputs = self._project.find_cached_outputs(
                            "export.csv", [spec], params={}
                        )
                    if outputs:
                        exported.append(outputs[0].resolve(self._project.root))
                except Exception as exc:  # noqa: BLE001
                    errors.append((spec.name, str(exc)))
        finally:
            QApplication.restoreOverrideCursor()
        self._refresh_resource_tree()
        if errors:
            QMessageBox.warning(
                self,
                "导出完成（有错误）",
                f"成功 {len(exported)} 个，失败 {len(errors)} 个。\n\n"
                + "\n".join(f"• {n}: {e}" for n, e in errors[:5]),
            )
        elif exported:
            self.statusBar().showMessage(
                f"已通过 export.csv 导出 {len(exported)} 个光谱表"
            )

    def _on_rename_selected(self) -> None:
        if self._project is None:
            QMessageBox.information(self, "需要项目", "请先用 File → Open Project… 打开一个项目。")
            return
        art_id = self._selected_artifact_id()
        if art_id is None:
            QMessageBox.information(self, "重命名", "先在左侧选中一个数据集或产物。")
            return
        art = self._project.get_artifact(art_id)
        if art is None:
            return
        name, ok = QInputDialog.getText(self, "重命名", "新名称：", text=art.name)
        if not ok or not name.strip() or name.strip() == art.name:
            return
        self._project.rename_artifact(art_id, name)
        # Open tabs keep the old caption unless we refresh them too.
        view = self._open_views.get(art_id)
        if view is not None:
            idx = self.tabs.indexOf(view)
            if idx >= 0:
                self.tabs.setTabText(idx, name.strip())
        self._refresh_resource_tree()
        self.statusBar().showMessage(f"已重命名为 {name.strip()}")

    def _on_edit_wavelength(self) -> None:
        """Fix a wrong wavelength axis without deleting and re-importing."""
        if self._project is None:
            QMessageBox.information(self, "需要项目", "请先用 File → Open Project… 打开一个项目。")
            return
        art_id = self._selected_artifact_id()
        if art_id is None:
            QMessageBox.information(self, "修改波长", "先在左侧选中一个数据集。")
            return
        art = self._project.get_artifact(art_id)
        if art is None or art.kind != ArtifactKind.CUBE:
            QMessageBox.information(self, "修改波长", "只有数据集（cube）才有波长轴。")
            return
        _, wl = self._load_cube_for(art)
        from plant_hsi.ui.wavelength_dialog import WavelengthDialog

        dlg = WavelengthDialog(self, band_count=len(wl) if wl else None)
        dlg.setWindowTitle(f"修改波长 — {art.name}")
        dlg.custom_check.setChecked(True)
        if wl:
            dlg.start_spin.setValue(float(wl[0]))
            if len(wl) > 1:
                dlg.step_spin.setValue(float(wl[1] - wl[0]))
        if not dlg.exec():
            return
        values = dlg.values()
        if values is None:
            return
        start, step = values
        n = len(wl) if wl else 0
        if n == 0:
            QMessageBox.warning(self, "修改波长", "读不到波段数，无法修改。")
            return
        axis = [start + i * step for i in range(n)]
        try:
            self._project.set_wavelengths(art_id, axis)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "修改失败", f"{type(exc).__name__}: {exc}")
            return
        self._view_wl[art_id] = axis
        view = self._open_views.get(art_id)
        if view is not None:
            view.wl = np.asarray(axis, dtype=float)
            view._on_band_changed(view.band_slider.value())
            self._bind_panel(view)
        self.statusBar().showMessage(
            f"{art.name} 波长已更新：{axis[0]:.2f}–{axis[-1]:.2f} nm，共 {n} 波段"
        )

    def _on_show_properties(self) -> None:
        if self._project is None:
            QMessageBox.information(self, "需要项目", "请先用 File → Open Project… 打开一个项目。")
            return
        art_id = self._selected_artifact_id()
        if art_id is None:
            QMessageBox.information(self, "属性", "先在左侧选中一行。")
            return
        art = self._project.get_artifact(art_id)
        if art is None:
            return
        self._show_artifact_properties(art_id, art)

    def _show_artifact_properties(self, art_id: str, art: ArtifactRef) -> None:
        assert self._project is not None
        path = art.resolve(self._project.root)
        lines = [
            f"名称：{art.name}",
            f"ID：{art.id}",
            f"类型：{art.kind.value}",
            f"位置：{path}",
            f"存在：{'是' if path.exists() else '否（文件已丢失）'}",
            f"大小：{_fmt_size(art.size) or '—'}",
            f"上游：{', '.join(art.parents) if art.parents else '无'}",
            f"产生它的运行：{art.created_by_run or '—'}",
        ]
        if art.kind == ArtifactKind.CUBE and path.exists():
            try:
                import zarr

                arr = zarr.open_array(str(path), mode="r")
                lines.insert(3, f"形状（行×列×波段）：{tuple(arr.shape)}")
                lines.insert(4, f"数据类型：{arr.dtype}")
            except Exception as exc:  # noqa: BLE001
                lines.insert(3, f"读取失败：{exc}")
            _, wl = self._load_cube_for(art)
            if wl:
                lines.append(f"波长：{wl[0]:.2f} – {wl[-1]:.2f} nm（{len(wl)} 波段）")
        deps = self._project.dependents_of(art_id)
        lines.append(f"下游产物：{len(deps)} 个")
        if art.kind == ArtifactKind.MODEL:
            algorithm = str((art.metadata or {}).get("algorithm", ""))
            panel = "深度学习 / DC²Net" if algorithm == "DC2Net" else "建模"
            lines.append(
                f"复用：在{panel}面板点「载入已有模型…」即可直接预测/推理，无需重新训练"
            )
        box = QMessageBox(self)
        box.setWindowTitle(f"属性 — {art.name}")
        box.setText("\n".join(lines))
        box.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        box.exec()

    def _on_reveal_selected(self) -> None:
        if self._project is None:
            QMessageBox.information(self, "需要项目", "请先用 File → Open Project… 打开一个项目。")
            return
        art_id = self._selected_artifact_id()
        target = self._project.root
        if art_id is not None:
            art = self._project.get_artifact(art_id)
            if art is not None:
                p = art.resolve(self._project.root)
                target = p if p.is_dir() else p.parent
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(target)))

    def _on_export_view_png(self) -> None:
        view = self.tabs.currentWidget()
        if not isinstance(view, HsiImageView):
            QMessageBox.information(self, "导出图像", "先打开一个数据集影像标签页。")
            return
        idx = self.tabs.currentIndex()
        default = f"{self.tabs.tabText(idx) or 'view'}.png"
        path, _ = QFileDialog.getSaveFileName(
            self, "导出当前视图为 PNG", default, "PNG image (*.png)"
        )
        if not path:
            return
        if view.export_png(path):
            self.statusBar().showMessage(f"已导出 {path}")
        else:
            QMessageBox.critical(self, "导出失败", f"无法写入 {path}")

    def _bind_panel(self, widget: QWidget | None) -> None:
        """Point the per-image panels at whichever view is in front."""
        if self._project is None or widget is None:
            self._bound_art_id = None
            self.seg_panel.unbind()
            if self.dl_panel is not None:
                self.dl_panel.unbind()
            return
        for aid, view in self._open_views.items():
            if view is widget:
                art = self._project.get_artifact(aid)
                if art is not None:
                    self._bound_art_id = aid
                    self.seg_panel.bind(self._project, art, view, self._view_wl.get(aid))
                    if self.dl_panel is not None:
                        self.dl_panel.bind(self._project, art)
                return
        self._bound_art_id = None
        self.seg_panel.unbind()
        if self.dl_panel is not None:
            self.dl_panel.unbind()

    def _close_tab(self, idx: int) -> None:
        w = self.tabs.widget(idx)
        if w is None:
            return
        # Find matching artifact and forget it
        for aid, view in list(self._open_views.items()):
            if view is w:
                del self._open_views[aid]
                self._view_wl.pop(aid, None)
                break
        self.tabs.removeTab(idx)
        w.setParent(None)
        w.deleteLater()
        self._bind_panel(self.tabs.currentWidget())

    # ---------------------------------------------------------- helpers
    def _reset_views(self) -> None:
        """Drop every open viewer (used when the project changes under us)."""
        self._bound_art_id = None
        self.seg_panel.unbind()
        self.preprocess_panel.unbind()
        self.model_panel.unbind()
        if self.dl_panel is not None:
            self.dl_panel.unbind()
        while self.tabs.count():
            w = self.tabs.widget(0)
            self.tabs.removeTab(0)
            if w is not None:
                w.setParent(None)
                w.deleteLater()
        self._open_views.clear()
        self._view_wl.clear()

    def _refresh_resource_tree(self) -> None:
        self.tree.clear()
        header = self.tree.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Interactive)
        header.resizeSection(2, 90)
        if self._project is None:
            root = QTreeWidgetItem(self.tree, ["(no project open)", "", ""])
            root.setFlags(root.flags() & ~Qt.ItemFlag.ItemIsSelectable)
            return
        prj = self._project
        project_item = QTreeWidgetItem(
            self.tree, [prj.meta.name, prj.meta.project_id, str(prj.root)]
        )
        project_item.setFlags(project_item.flags() & ~Qt.ItemFlag.ItemIsSelectable)

        datasets_item = QTreeWidgetItem(project_item, ["Datasets", "", ""])
        masks_item = QTreeWidgetItem(project_item, ["Masks & ROIs", "", ""])
        runs_item = QTreeWidgetItem(project_item, ["Runs", "", ""])

        for row in prj.list_artifacts():
            if row.kind == ArtifactKind.CUBE:
                parent = datasets_item
            elif row.kind in (ArtifactKind.MASK, ArtifactKind.SPECTRA):
                parent = masks_item
            else:
                parent = project_item
            item = QTreeWidgetItem(parent, [row.name, row.kind.value, _fmt_size(row.size)])
            item.setData(0, Qt.ItemDataRole.UserRole, row.id)
            item.setToolTip(0, row.name)

        for run in prj.list_runs():
            QTreeWidgetItem(runs_item, [run.id, run.step, run.status.value])

        self.tree.expandAll()

    def _load_cube_for(self, art: ArtifactRef) -> tuple[np.ndarray | None, list[float] | None]:
        """Load Zarr CUBE artifact and return ``(cube, wavelength)``."""
        assert self._project is not None
        import zarr

        path = art.resolve(self._project.root)
        if art.kind != ArtifactKind.CUBE or not path.exists():
            return None, None
        arr = zarr.open_array(str(path), mode="r")
        cube = np.asarray(arr[:]).astype(np.float32)
        wl: list[float] | None = None
        meta_path = path / ".phs_meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            wl = [float(v) for v in meta.get("wavelength_nm", [])]
        return cube, wl


def _fmt_size(n: int) -> str:
    if n <= 0:
        return ""
    x: float = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if x < 1024:
            return f"{x:.1f} {unit}"
        x /= 1024
    return f"{x:.1f} TB"
