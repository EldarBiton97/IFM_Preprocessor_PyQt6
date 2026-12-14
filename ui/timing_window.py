"""Optional photon-timing diagnostics viewer, separate from the main UI."""

from __future__ import annotations

import json
from pathlib import Path

from PyQt6.QtWidgets import (
    QDialog, QFileDialog, QHBoxLayout, QLabel, QMessageBox, QPlainTextEdit,
    QPushButton, QTabWidget, QVBoxLayout)

from ui.plot_widget import PlotWidget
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
        self.plots = []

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
            plot = PlotWidget((13, 9))
            plot.redraw = lambda plot=plot, population=population: self.draw_plot(plot, population)
            plot.redraw()
            tabs.addTab(plot, title)
            self.plots.append(plot)

        notes = QPlainTextEdit()
        notes.setReadOnly(True)
        notes.setPlainText(json.dumps(photon_timing_report(data), indent=2, allow_nan=False))
        tabs.addTab(notes, "Report and warnings")

    def draw_plot(self, plot, population):
        photon_timing_figure(self.data, population, figure=plot.fig, axes=plot.axes(3, 2))
        plot.done()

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
                for plot, suffix in zip(self.plots, ("before", "after")):
                    plot.save(Path(folder) / f"photon_timing_{suffix}.png")
            except Exception as exc:
                QMessageBox.critical(self, "Save failed", str(exc))
            else:
                QMessageBox.information(self, "Saved", "Both PNG figures were saved.")
