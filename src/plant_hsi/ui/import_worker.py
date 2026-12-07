"""Background worker for raw dataset import.

Importing a 10 GB cube takes minutes; running it on the GUI thread freezes
the window. This worker opens its **own** ``Project`` connection (SQLite
connections are bound to their creating thread), reports progress, and lets
the user cancel between files. The main thread refreshes the tree and
resyncs ID counters when it finishes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import QThread, Signal

from plant_hsi.core.project import Project
from plant_hsi.io.import_pipeline import import_raw_file


class ImportWorker(QThread):
    """Import a list of ``(primary, companions)`` groups without blocking the UI."""

    progress = Signal(int, int, str)  # done, total, current file name
    file_failed = Signal(str, str)  # path, message
    completed = Signal(int)  # imported cube count (0 when cancelled early)

    def __init__(
        self,
        root: Path,
        groups: list[tuple[Path, list[Path]]],
        wl_params: dict[str, Any] | None = None,
        parent: Any = None,
    ) -> None:
        super().__init__(parent)
        self._root = Path(root)
        self._groups = groups
        self._wl_params = wl_params
        self._cancelled = False

    def request_cancel(self) -> None:
        self._cancelled = True
        self.requestInterruption()

    def run(self) -> None:  # noqa: D401 — QThread entry point
        imported = 0
        total = len(self._groups)
        try:
            prj = Project.open(self._root)
        except Exception as exc:  # noqa: BLE001 — surface and still finish cleanly
            # Opening the project must never leave the progress dialog waiting
            # forever for a ``completed`` signal that never comes.
            self.file_failed.emit(str(self._root), f"{type(exc).__name__}: {exc}")
            self.completed.emit(0)
            return
        try:
            for index, (src, companions) in enumerate(self._groups, start=1):
                if self._cancelled or self.isInterruptionRequested():
                    break
                self.progress.emit(index - 1, total, src.name)
                try:
                    imported += import_raw_file(prj, src, companions, self._wl_params)
                except Exception as exc:  # noqa: BLE001 — surface per-file failures
                    self.file_failed.emit(str(src), f"{type(exc).__name__}: {exc}")
                self.progress.emit(index, total, src.name)
        finally:
            prj.close()
        self.completed.emit(imported)
