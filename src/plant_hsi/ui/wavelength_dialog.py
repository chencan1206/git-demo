"""Wavelength settings shown before a RAW dataset is imported.

Hyperspectral cubes frequently arrive without any wavelength metadata — a
plain GeoTIFF stack carries shape and pixels, nothing else. The importer then
falls back to a 400–950 nm guess, which silently puts every spectrum on the
wrong axis. This dialog lets the user pin the sensor's real start wavelength
and band spacing for the files they are about to import.
"""

from __future__ import annotations

from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QVBoxLayout,
)


class WavelengthDialog(QDialog):
    """Ask how per-band wavelengths should be assigned on import.

    ``band_count`` is the detected band count of the first selected file; it
    only drives the live "end wavelength" preview. Files are expanded to their
    own band count at import time, so a batch with mixed band counts still
    works.
    """

    def __init__(
        self,
        parent=None,  # noqa: ANN001 — QWidget | None
        band_count: int | None = None,
        file_count: int = 1,
    ) -> None:
        super().__init__(parent)
        self._band_count = band_count if band_count and band_count > 0 else None
        self.setWindowTitle("Import — wavelength settings")
        self.setModal(True)

        root = QVBoxLayout(self)

        intro = QLabel(
            f"About to import {file_count} file(s).\n"
            "If these files carry no wavelength metadata, PHS Studio assumes "
            "400–950 nm spread evenly across the bands."
        )
        intro.setWordWrap(True)
        root.addWidget(intro)

        self.custom_check = QCheckBox("指定真实波长（起始波长 + 波段间隔）")
        self.custom_check.setChecked(False)
        root.addWidget(self.custom_check)

        self.start_spin = QDoubleSpinBox()
        self.start_spin.setRange(200.0, 2500.0)
        self.start_spin.setDecimals(2)
        self.start_spin.setSingleStep(0.5)
        self.start_spin.setValue(400.0)
        self.start_spin.setSuffix(" nm")

        self.step_spin = QDoubleSpinBox()
        self.step_spin.setRange(0.01, 100.0)
        self.step_spin.setDecimals(3)
        self.step_spin.setSingleStep(0.1)
        self.step_spin.setValue(2.71)  # 400–950 nm over 204 bands
        self.step_spin.setSuffix(" nm")

        self.bands_label = QLabel()
        self.end_label = QLabel()

        form = QFormLayout()
        form.addRow("起始波长", self.start_spin)
        form.addRow("波段间隔", self.step_spin)
        form.addRow("波段数", self.bands_label)
        form.addRow("结束波长", self.end_label)
        root.addLayout(form)

        self.hint = QLabel("勾选后将覆盖文件或 .hdr 中自带的波长信息。")
        self.hint.setWordWrap(True)
        self.hint.setStyleSheet("color: #666;")
        root.addWidget(self.hint)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

        self.custom_check.toggled.connect(self._sync_enabled)
        self.start_spin.valueChanged.connect(self._sync_preview)
        self.step_spin.valueChanged.connect(self._sync_preview)
        self._sync_enabled(self.custom_check.isChecked())

        self.setMinimumWidth(360)

    # ------------------------------------------------------------------ state
    def _sync_enabled(self, enabled: bool) -> None:
        self.start_spin.setEnabled(enabled)
        self.step_spin.setEnabled(enabled)
        self.hint.setVisible(enabled)
        self._sync_preview()

    def _sync_preview(self) -> None:
        if self._band_count is None:
            self.bands_label.setText("按文件自动识别")
            self.end_label.setText("按文件自动计算")
            return
        n = self._band_count
        self.bands_label.setText(str(n))
        end = self.start_spin.value() + self.step_spin.value() * (n - 1)
        self.end_label.setText(f"{end:.2f} nm")

    def values(self) -> tuple[float, float] | None:
        """Return ``(start_nm, step_nm)``, or ``None`` to keep file/default."""
        if not self.custom_check.isChecked():
            return None
        return float(self.start_spin.value()), float(self.step_spin.value())
