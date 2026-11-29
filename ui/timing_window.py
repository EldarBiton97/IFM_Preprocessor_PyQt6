"""Optional photon-timing diagnostics viewer, separate from the main UI."""

from __future__ import annotations

import json
from pathlib import Path

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from PyQt6.QtWidgets import (
    QDialog, QFileDialog, QHBoxLayout, QLabel, QMessageBox, QPlainTextEdit,
    QPushButton, QTabWidget, QVBoxLayout, QWidget,
)

from analysis.timing_diagnostics import (
    export_photon_timing_report, photon_timing_figure, photon_timing_report,
)


class PhotonTimingDialog(QDialog):
    """Inspect uncorrected relative timing both before and after energy cuts."""

    def __init__(self, data, parent=None):
        super().__init__(parent)
        self.data = data
        self.setWindowTitle("Photon Timing Diagnostics — relative measurements only")
        self.resize(1300, 860)
        self.figures = []
        self.canvases = []

        layout = QVBoxLayout(self)
        buttons = QHBoxLayout()
        save_json = QPushButton("Save compact JSON")
        save_json.clicked.connect(self.save_report)
        buttons.addWidget(save_json)
        save_png = QPushButton("Save both PNG plots")
        save_png.clicked.connect(self.save_plots)
        buttons.addWidget(save_png)
        buttons.addWidget(QLabel("Measurements only: no time-walk correction is applied."))
        buttons.addStretch(1)
        layout.addLayout(buttons)

        tabs = QTabWidget()
        layout.addWidget(tabs, 1)
        for population, title in enumerate(("Before energy selection", "After energy selection")):
            tab = QWidget()
            tab_layout = QVBoxLayout(tab)
            fig = photon_timing_figure(data, population)
            canvas = FigureCanvasQTAgg(fig)
            tab_layout.addWidget(NavigationToolbar2QT(canvas, tab))
            tab_layout.addWidget(canvas, 1)
            tabs.addTab(tab, title)
            self.figures.append(fig)
            self.canvases.append(canvas)

        notes = QPlainTextEdit()
        notes.setReadOnly(True)
        notes.setPlainText(json.dumps(photon_timing_report(data), indent=2, allow_nan=False))
        tabs.addTab(notes, "Report and warnings")

    def save_report(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save photon timing report", "photon_timing_diagnostics.json",
            "JSON files (*.json)",
        )
        if path:
            try:
                export_photon_timing_report(path, self.data)
            except Exception as exc:
                QMessageBox.critical(self, "Save failed", str(exc))
            else:
                QMessageBox.information(self, "Saved", f"Report saved:\n{path}")

    def save_plots(self):
        folder = QFileDialog.getExistingDirectory(self, "Save diagnostic PNG plots")
        if folder:
            try:
                for fig, suffix in zip(self.figures, ("before", "after")):
                    fig.savefig(Path(folder) / f"photon_timing_{suffix}.png", dpi=160)
            except Exception as exc:
                QMessageBox.critical(self, "Save failed", str(exc))
            else:
                QMessageBox.information(self, "Saved", "Both PNG figures were saved.")
