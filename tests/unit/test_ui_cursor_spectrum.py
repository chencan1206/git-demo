"""UI 回归：DN 数据的光谱纵轴、光标位置保持、单击定位、面板滚动。"""

from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication, QScrollArea  # noqa: E402

from plant_hsi.ui.hsi_view import HsiImageView  # noqa: E402
from plant_hsi.ui.main_window import MainWindow  # noqa: E402


class _Point:
    def __init__(self, x: float, y: float) -> None:
        self._x, self._y = x, y

    def x(self) -> float:
        return self._x

    def y(self) -> float:
        return self._y


class _Event:
    """只带 position() 的假鼠标事件。"""

    def __init__(self, x: float, y: float) -> None:
        self._x, self._y = x, y

    def position(self) -> _Point:
        return _Point(self._x, self._y)


class _Pixmap:
    def __init__(self, w: int, h: int) -> None:
        self._w, self._h = w, h

    def width(self) -> int:
        return self._w

    def height(self) -> int:
        return self._h


def _view() -> HsiImageView:
    cube = np.full((48, 352, 8), 30000.0, dtype=np.float32)
    view = HsiImageView(cube, wavelength_nm=list(np.linspace(400, 1009, 8)))
    view.image_label.resize(352, 48)
    view.image_label.pixmap = lambda: _Pixmap(352, 48)  # type: ignore[method-assign]
    return view


def test_spectrum_axis_autoscales_for_dn(qapp: QApplication) -> None:
    view = _view()
    view._update_spectrum()
    lo, hi = view._ax.get_ylim()
    assert hi > 1000.0, f"DN 数据的纵轴仍被压在 0–1：{(lo, hi)}"


def test_spectrum_axis_keeps_reflectance_range(qapp: QApplication) -> None:
    cube = np.full((6, 7, 4), 0.4, dtype=np.float32)
    view = HsiImageView(cube)
    view._update_spectrum()
    assert view._ax.get_ylim()[1] <= 1.0


def test_cursor_survives_mouse_leaving_image(qapp: QApplication) -> None:
    view = _view()
    view.set_cursor(20, 150)
    view._set_cursor_from_event(_Event(176, -30))  # 上方边距
    view._set_cursor_from_event(_Event(500, 24))  # 右侧边距
    assert view.cursor_position() == (20, 150)


def test_click_positions_cursor(qapp: QApplication) -> None:
    view = _view()
    view._on_mouse_press(_Event(176, 24))
    assert view.cursor_position() == (24, 176)


def test_docks_are_scrollable(qapp: QApplication) -> None:
    win = MainWindow()
    for dock in (win.seg_dock, win.preprocess_dock, win.model_dock):
        area = dock.widget()
        assert isinstance(area, QScrollArea)
        assert area.widgetResizable() is True
    win.close()
