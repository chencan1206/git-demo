"""Shared fixtures for the plant-hsi-studio test suite."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

# Ensure the package under test is on sys.path once for every test session.
ROOT = Path(__file__).resolve().parents[1]  # plant-hsi-studio/
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


# Qt allows exactly one QApplication per process, and it has to outlive every
# widget it created. Holding a single module-level reference for the whole
# session stops per-file fixtures from destroying and re-creating it, which
# makes the interpreter segfault on exit (pytest returns 139).
_QAPP = None


@pytest.fixture(scope="session")
def qapp():  # noqa: ANN201 — QApplication
    global _QAPP
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    if _QAPP is None:
        _QAPP = QApplication.instance() or QApplication([])
    return _QAPP


def pytest_sessionfinish(session, exitstatus):  # noqa: ARG001
    """Destroy leftover widgets while the QApplication is still alive.

    PySide6 deletes any QObject that still has a Python wrapper from an atexit
    hook, by which point ``QApplication`` is already going away — the result is
    a segfault after the tests have all passed (pytest exits with code 139).
    Closing and flushing the top-level widgets first leaves nothing for that
    hook to trip over.
    """
    if _QAPP is None:
        return
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        return
    for widget in app.topLevelWidgets():
        widget.close()
        widget.deleteLater()
    app.processEvents()


@pytest.fixture()
def synthetic_scene() -> dict[str, object]:
    """Small two-class scene: 12 leaves (6 per class) on 20 bands."""
    rng = np.random.default_rng(7)
    height, width, bands = 120, 160, 20
    cube = rng.normal(0.3, 0.02, (height, width, bands)).astype(np.float32)
    labels = np.zeros((height, width), dtype=np.int32)
    class_map: dict[int, str] = {}
    leaf = 1
    for row in (10, 48, 86):
        for col in (10, 50, 90, 130):
            healthy = col < 80
            cube[row : row + 24, col : col + 24, :] += 0.25 if healthy else -0.15
            labels[row : row + 24, col : col + 24] = leaf
            class_map[leaf] = "healthy" if healthy else "diseased"
            leaf += 1
    return {
        "cube": cube,
        "labels": labels,
        "class_map": class_map,
        "wavelength": [400.0 + i * 20.0 for i in range(bands)],
    }
