"""The PyQt6 application: controls, task coordination, and QC plot selection.

The UI is deliberately separate from the scientific pipeline:

  core.reconstruction.process_dataset  -> ProcessedData (immutable by the UI)
  analysis.histograms.compute_qc       -> display/export histogram arrays
  ui.plots.PlotPanel                   -> visible curves and figure labels
  data_export.hdf5_export              -> saved reconstructed event data

Clock unwrapping, pixel-energy inversion and charge-sharing remain exclusively
in core/, and are never reimplemented or altered by the interface.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from PyQt6.QtCore import Qt, QThread
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QFormLayout,
    QFrame, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox,
    QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QSpinBox, QSplitter,
    QTabWidget, QVBoxLayout, QWidget,
)

from analysis.histograms import (
    compute_qc, plot_histogram_edges, validate_energy_bounds,
)
from analysis.cluster_size_spectra import exact_cluster_spectra
from ui.cluster_spectrum_controls import ClusterSpectrumControls
from ui.spatial_spectrum_panel import SpatialSpectrumPanel
from analysis.timing_diagnostics import (
    NEIGHBOR_DT_MAX_NS, PhotonTimingConfig, export_photon_timing_report,
)
from analysis.localization_diagnostics import LocalizationConfig, COMPETING, REPEAT
from ui.localization_panel import LocalizationPanel
from analysis.port_diagnostics import load_port_rois
from ui.port_panel import PortPanel
from ui.occupancy_panel import OccupancyPanel
from ui.pnr_panel import PNRPanel
from ui.pair_panel import PairPanel
from ui.window_sweep_panel import WindowSweepPanel
from ui.dead_time_panel import DeadTimePanel
from ui.detector_image import DetectorImagePanel
from ui.roi_size_panel import ROISizePanel
from core.reconstruction import process_dataset
from core.calibration import summarize_calibration_audits
from core.t3p_reader import acquisition_file_key
from data_export.hdf5_export import export_processed_hdf5
from data_export.diagnostics_export import build_report, save_report
from ui.plots import PlotPanel, default_plot_styles
from ui.timing_window import PhotonTimingDialog
from ui.workers import BackgroundTask

DEFAULT_CALIBRATION_PATH = "/mnt/data/eldar/Eldar_IFM/AdvaPIX-D04-W0126-2.xml"


class MainWindow(QMainWindow):
    """Select T3P files, reconstruct photons, inspect spectra, and export HDF5."""

    def __init__(self, cpu_workers: int | None = None,
                 calibration_path: str | None = None):
        super().__init__()
        self.setWindowTitle("IFM Preprocessor — Timepix3 / PyQt6")
        self.resize(1540, 950)
        self.setMinimumSize(1120, 720)

        self.folder_path = ""
        self.selected_t3p_files: list[str] = []
        self.calibration_path = ""
        self.port_rois = None
        self.processed_data = None
        self.qc = None
        self._cluster_size_counts = None
        self.plot_context = None
        self.plot_styles = default_plot_styles()
        self._running_thread: QThread | None = None
        self._running_worker: BackgroundTask | None = None
        self._timing_dialogs = []

        self._build_ui(cpu_workers)
        self._apply_style()
        if calibration_path is None:
            if DEFAULT_CALIBRATION_PATH and Path(DEFAULT_CALIBRATION_PATH).is_file():
                self._set_calibration_path(DEFAULT_CALIBRATION_PATH, invalidate=False)
        elif calibration_path:
            self._set_calibration_path(calibration_path, invalidate=False)

        if self.calibration_path:
            prefix = "Default calibration selected" if calibration_path is None else "Calibration selected"
            self.statusBar().showMessage(
                f"Ready — choose T3P acquisitions (calibration: {Path(self.calibration_path).name})"
            )
            self._set_summary(
                f"{prefix}: {self.calibration_path}\n\n"
                "Choose T3P acquisitions, then run reconstruction. Acquisitions are processed "
                "in r-number order."
            )
        else:
            self._set_summary("Choose T3P acquisitions and an XML calibration file, "
                              "then run reconstruction. Acquisitions are processed "
                              "in r-number order.")

    def _build_ui(self, cpu_workers):
        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.setCentralWidget(splitter)

        sidebar_scroll = QScrollArea()
        sidebar_scroll.setWidgetResizable(True)
        sidebar_scroll.setFrameShape(QFrame.Shape.NoFrame)
        sidebar_scroll.setMinimumWidth(365)
        sidebar_scroll.setMaximumWidth(560)
        sidebar = QWidget()
        form = QVBoxLayout(sidebar)
        form.setContentsMargins(14, 14, 12, 14)
        form.setSpacing(11)
        title = QLabel("IFM · Photon Preprocessor")
        title.setObjectName("SidebarTitle")
        form.addWidget(title)
        subtitle = QLabel("Acquire → unwrap clocks → calibrate → cluster → plot")
        subtitle.setWordWrap(True)
        form.addWidget(subtitle)

        files_box = QGroupBox("1 · Input files")
        files_layout = QVBoxLayout(files_box)
        self.files_label = QLabel("No T3P acquisitions selected")
        self.files_label.setWordWrap(True)
        files_layout.addWidget(self.files_label)
        self.files_button = QPushButton("Choose T3P files…")
        self.files_button.clicked.connect(self._choose_files)
        files_layout.addWidget(self.files_button)
        self.folder_button = QPushButton("Choose all T3P in folder…")
        self.folder_button.clicked.connect(self._choose_folder)
        files_layout.addWidget(self.folder_button)
        self.calibration_label = QLabel("No calibration XML selected")
        self.calibration_label.setWordWrap(True)
        files_layout.addWidget(self.calibration_label)
        self.calibration_button = QPushButton("Choose calibration XML…")
        self.calibration_button.clicked.connect(self._choose_calibration)
        files_layout.addWidget(self.calibration_button)
        form.addWidget(files_box)

        reconstruction_box = QGroupBox("2 · Reconstruction")
        reconstruction_form = QFormLayout(reconstruction_box)
        self.entries = {}
        self._add_field(reconstruction_form, "Dataset label", "dataset_label", "Bomb Out")
        self._add_field(reconstruction_form, "Charge window (ns)", "charge_window_ns", "150")
        self._add_field(reconstruction_form, "Maximum span (ns)", "maximum_span_ns", "250")
        self.timeline_mode = QComboBox()
        self.timeline_mode.addItem("Contiguous 300 s blocks", "contiguous")
        self.timeline_mode.addItem("Wall-clock (.info)", "wall_clock")
        reconstruction_form.addRow("Acquisition alignment", self.timeline_mode)
        self.threshold_fallback = QCheckBox("Use .info threshold for low-ToT skirt pixels")
        self.threshold_fallback.setChecked(True)
        reconstruction_form.addRow(self.threshold_fallback)
        self.cpu_spin = QSpinBox()
        self.cpu_spin.setRange(0, 256)
        self.cpu_spin.setSpecialValueText("Auto")
        self.cpu_spin.setValue(cpu_workers or 0)
        reconstruction_form.addRow("CPU workers", self.cpu_spin)
        form.addWidget(reconstruction_box)

        selection_box = QGroupBox("3 · Preview & export selection")
        selection_form = QFormLayout(selection_box)
        self._add_field(selection_form, "Start time (s)", "time_start_s", "0")
        self._add_field(selection_form, "End time (s)", "time_end_s", "1200")
        self._add_field(selection_form, "Timeline bin (s)", "timeline_bin_s", "1")
        self._add_field(selection_form, "Energy min (keV)", "energy_min_keV", "0")
        self._add_field(selection_form, "Energy max (keV)", "energy_max_keV", "60")
        self._add_field(selection_form, "Spectrum bin (keV)", "energy_bin_width_keV", "0.3333333333")
        self._add_field(selection_form, "Time-walk bin (ns)", "neighbor_dt_bin_width_ns", "2")
        form.addWidget(selection_box)

        timing_box = QGroupBox("4 · Optional photon timing diagnostics")
        timing_form = QFormLayout(timing_box)
        self.timing_check = QCheckBox("Capture diagnostics during reconstruction")
        timing_form.addRow(self.timing_check)
        note = QLabel("Analysis only; no ToA correction. Changing the time/energy "
                      "limits or diagnostics bins requires reconstruction again.")
        note.setWordWrap(True)
        timing_form.addRow(note)
        self.timing_entries = {}
        self._add_field(timing_form, "Pixel-energy edges", "edges", "0:60:2", self.timing_entries)
        self._add_field(timing_form, "Histogram step (ns)", "step", "1.5625", self.timing_entries)
        self._add_field(timing_form, "Min clusters per bin", "minimum", "100", self.timing_entries)
        timing_note = QLabel("Edges: start:stop:step or comma-separated values")
        timing_note.setWordWrap(True)
        timing_form.addRow(timing_note)
        self.timing_button = QPushButton("View / save timing diagnostics…")
        self.timing_button.clicked.connect(self._open_timing_diagnostics)
        timing_form.addRow(self.timing_button)
        form.addWidget(timing_box)

        localization_box = QGroupBox("5 · Optional localization diagnostics")
        localization_form = QFormLayout(localization_box)
        self.localization_check = QCheckBox("Capture localization diagnostics")
        localization_form.addRow(self.localization_check)
        self.localization_entries = {}
        for label, key, value in (
            ("Energy margins (keV)", "thresholds", "0, 0.01, 0.1, 0.25, 0.5, 1"),
            ("Margin bin (keV)", "bin", "0.05"),
            ("Margin histogram max (keV)", "max", "60"),
            ("Map threshold (keV)", "map", "0.5"),
            ("Fraction histogram bins", "fraction_bins", "100"),
        ):
            self._add_field(localization_form, label, key, value, self.localization_entries)
        localization_note = QLabel("Read-only observer. Capture settings and time/energy cuts are fixed at reconstruction. No new photon HDF5 fields.")
        localization_note.setWordWrap(True)
        localization_form.addRow(localization_note)
        form.addWidget(localization_box)
        port_box = QGroupBox("6 · Optional IFM port diagnostics")
        port_layout = QVBoxLayout(port_box)
        self.roi_label = QLabel("No IFM ROI JSON selected"); self.roi_label.setWordWrap(True)
        port_layout.addWidget(self.roi_label)
        self.roi_button = QPushButton("Load IFM port ROIs JSON…")
        self.roi_button.clicked.connect(self._choose_port_rois); port_layout.addWidget(self.roi_button)
        self.roi_clear = QPushButton("Clear ROI selection")
        self.roi_clear.clicked.connect(self._clear_port_rois); port_layout.addWidget(self.roi_clear)
        self.occupancy_check = QCheckBox("Capture sparse alternatives for occupancy sensitivity")
        self.occupancy_check.setChecked(True); port_layout.addWidget(self.occupancy_check)
        roi_note = QLabel("Loading ROIs enables localization capture. Both layouts are evaluated on the same acquisition. Reconstruct after changing the ROIs.")
        roi_note.setWordWrap(True); port_layout.addWidget(roi_note)
        form.addWidget(port_box)

        actions_box = QGroupBox("7 · Actions")
        actions_layout = QVBoxLayout(actions_box)
        self.process_button = QPushButton("Reconstruct photons")
        self.process_button.setObjectName("PrimaryButton")
        self.process_button.clicked.connect(self._start_processing)
        actions_layout.addWidget(self.process_button)
        self.recommended_button = QPushButton("Use recommended window & re-cluster")
        self.recommended_button.clicked.connect(self._recluster_recommended)
        actions_layout.addWidget(self.recommended_button)
        self.preview_button = QPushButton("Refresh all QC plots")
        self.preview_button.clicked.connect(self._render_preview)
        actions_layout.addWidget(self.preview_button)
        self.export_button = QPushButton("Export reconstructed HDF5…")
        self.export_button.setObjectName("ExportButton")
        self.export_button.clicked.connect(self._choose_export_path)
        actions_layout.addWidget(self.export_button)
        self.qa_button = QPushButton("Export consolidated QA report…")
        self.qa_button.clicked.connect(self._choose_qa_path)
        actions_layout.addWidget(self.qa_button)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 1)
        self.progress_bar.setValue(0)
        self.progress_bar.hide()
        actions_layout.addWidget(self.progress_bar)
        form.addWidget(actions_box)

        summary_label = QLabel("Dataset & selection summary")
        summary_label.setObjectName("SummaryTitle")
        form.addWidget(summary_label)
        self.summary_box = QPlainTextEdit()
        self.summary_box.setReadOnly(True)
        self.summary_box.setMinimumHeight(195)
        form.addWidget(self.summary_box)
        form.addStretch(1)
        sidebar_scroll.setWidget(sidebar)
        splitter.addWidget(sidebar_scroll)

        plot_workspace = QWidget()
        plot_layout = QVBoxLayout(plot_workspace)
        plot_layout.setContentsMargins(10, 12, 12, 10)
        heading = QLabel("Quality-control plots")
        heading.setObjectName("PlotTitle")
        plot_layout.addWidget(heading)
        hint = QLabel("Switch spectrum curves on or off without reprocessing. "
                      "Edit bin widths in the sidebar and click Refresh all QC plots.")
        hint.setWordWrap(True)
        plot_layout.addWidget(hint)

        self.plot_tabs = QTabWidget()
        self.plot_tabs.setUsesScrollButtons(True)
        self.plot_tabs.setElideMode(Qt.TextElideMode.ElideNone)
        self.plot_panels = {}
        for kind, title in (("energy", "Energy spectrum"), ("timeline", "Photon timeline"),
                            ("dt", "Adjacent-pixel time-walk"), ("image", "Detector image")):
            if kind == "image":
                self.detector_image = DetectorImagePanel(self._run_in_background, lambda: self.dead_time_panel)
                panel = self.detector_image
            else:
                panel = PlotPanel(kind)
            panel.redraw = lambda panel=panel: self._draw_panel(panel) if self.qc is not None else panel.show_placeholder()
            self.plot_panels[kind] = panel
            if kind == "energy":
                energy_split = QSplitter(Qt.Orientation.Vertical)
                self.spectrum_controls = ClusterSpectrumControls()
                self.spectrum_controls.changed.connect(self._redraw_energy_only)
                energy_split.addWidget(panel)
                energy_split.addWidget(self.spectrum_controls)
                energy_split.setStretchFactor(0, 3)
                energy_split.setStretchFactor(1, 1)
                energy_split.setSizes([500, 230])
                energy_split.setChildrenCollapsible(False)
                self.plot_tabs.addTab(energy_split, title)
            elif kind == "dt":
                raw_tabs = QTabWidget()
                raw_tabs.addTab(panel, "Stored · full detector, all times")
                self.raw_pairs = PairPanel(self._run_in_background, raw=True)
                raw_tabs.addTab(self.raw_pairs, "Spatial / time selection")
                self.plot_tabs.addTab(raw_tabs, title)
            else:
                self.plot_tabs.addTab(panel, title)
        self.photon_pairs = PairPanel(self._run_in_background)
        self.plot_tabs.addTab(self.photon_pairs, "Photon-Pair Timing and Resolution")
        self.pair_panels = (self.raw_pairs, self.photon_pairs)
        self.spatial_spectrum_panel = SpatialSpectrumPanel(self._run_in_background, self)
        self.plot_tabs.addTab(self.spatial_spectrum_panel, "Spatial Energy Spectra")
        self.localization_panel = LocalizationPanel(self)
        self.plot_tabs.addTab(self.localization_panel, "Localization Diagnostics")
        self.port_panel = PortPanel(self)
        self.plot_tabs.addTab(self.port_panel, "IFM Port Diagnostics")
        self.occupancy_panel = OccupancyPanel(self._run_in_background, self)
        self.plot_tabs.addTab(self.occupancy_panel, "Port Occupancy Sensitivity")
        self.pnr_panel = PNRPanel(self._run_in_background, self)
        self.plot_tabs.addTab(self.pnr_panel, "PNR Validation")
        self.window_sweep_panel = WindowSweepPanel(self._run_in_background, self)
        self.plot_tabs.addTab(self.window_sweep_panel, "Charge Window Sensitivity")
        self.dead_time_panel = DeadTimePanel(self._run_in_background, self)
        self.plot_tabs.addTab(self.dead_time_panel, "Dead Time and Local Flux")
        self.roi_size_panel = ROISizePanel(self._run_in_background, self)
        self.plot_tabs.addTab(self.roi_size_panel, "ROI Size Sensitivity")
        plot_layout.addWidget(self.plot_tabs, 1)
        splitter.addWidget(plot_workspace)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([435, 1100])

        self.statusBar().showMessage("Ready — choose T3P acquisitions and calibration XML")
        self._set_busy(False)

    def _add_field(self, layout, label, key, initial, destination=None):
        widget = QLineEdit(initial)
        widget.setMinimumWidth(110)
        widget.setToolTip(label)
        layout.addRow(label, widget)
        if destination is None:
            destination = self.entries
        destination[key] = widget

    def _apply_style(self):
        self.setStyleSheet("""
            QMainWindow, QScrollArea { background: #f5f7fb; }
            QGroupBox { border: 1px solid #dce4ef; border-radius: 9px;
                        margin-top: 12px; padding-top: 10px; background: #ffffff;
                        font-weight: 600; color: #203450; }
            QGroupBox::title { subcontrol-origin: margin; left: 11px; padding: 0 5px; }
            QLineEdit, QComboBox, QSpinBox { padding: 6px; border: 1px solid #ccd8e8;
                                           border-radius: 5px; background: white; }
            QPushButton { padding: 8px 11px; border: 1px solid #cbd5e1;
                          border-radius: 6px; background: #eff4f9; color: #18324e; }
            QPushButton:hover { background: #e1edf9; }
            QPushButton:disabled { color: #94a3b8; background: #f2f4f7; }
            QPushButton#PrimaryButton { background: #5b3dad; color: white;
                                         border: none; font-weight: bold; padding: 12px; }
            QPushButton#PrimaryButton:hover { background: #4c3198; }
            QPushButton#ExportButton { background: #17834d; color: white;
                                        border: none; font-weight: bold; padding: 11px; }
            QPushButton#ExportButton:hover { background: #126e41; }
            QLabel#SidebarTitle { font-size: 21px; font-weight: bold; color: #122e51; }
            QLabel#PlotTitle { font-size: 22px; font-weight: bold; color: #122e51; }
            QLabel#SummaryTitle { font-size: 15px; font-weight: bold; color: #203450; }
            QTabWidget::pane { border: 1px solid #dbe5ef; background: white; }
            QPlainTextEdit { background: #fafdff; border: 1px solid #dce4ef;
                             border-radius: 6px; font-family: monospace; }
        """)

    def _set_summary(self, message: str):
        self.summary_box.setPlainText(message)

    def _put_field(self, key: str, value):
        self.entries[key].setText(str(value))

    def _number(self, key: str) -> float:
        try:
            value = float(self.entries[key].text().strip())
        except ValueError as exc:
            raise ValueError(f"Enter a number for {key.replace('_', ' ')}") from exc
        if not np.isfinite(value):
            raise ValueError(f"Use a finite number for {key.replace('_', ' ')}")
        return value

    def _set_acquisition_selection(self, paths):
        resolved = sorted({str(Path(path).resolve()) for path in paths},
                          key=acquisition_file_key)
        if not resolved:
            return
        if len({str(Path(path).parent) for path in resolved}) != 1:
            raise ValueError("Select T3P acquisitions from one folder only.")
        self.folder_path = str(Path(resolved[0]).parent)
        self.selected_t3p_files = resolved
        self._invalidate_reconstruction()
        names = [Path(path).name for path in resolved]
        self.files_label.setText(f"{len(names)} acquisition(s):\n" + "\n".join(names))
        self.files_label.setToolTip("\n".join(resolved))
        self._set_summary("Selected processing order:\n" + "\n".join(names) +
                          "\n\nEach file's clock is unwrapped before its pixel hits "
                          "are chronologically sorted and clustered.")
        if self.entries["dataset_label"].text().strip() in ("", "Bomb Out"):
            self._put_field("dataset_label", Path(self.folder_path).name)
        self.statusBar().showMessage(f"Selected {len(resolved)} acquisition(s)")

    def _choose_files(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Select Timepix3 T3P acquisitions", self.folder_path,
            "Timepix3 acquisitions (*.t3p);;All files (*)",
        )
        if paths:
            try:
                self._set_acquisition_selection(paths)
            except Exception as exc:
                self._show_error(str(exc))

    def _choose_folder(self):
        folder = QFileDialog.getExistingDirectory(
            self, "Choose folder containing T3P acquisitions", self.folder_path)
        if folder:
            try:
                paths = [str(p) for p in Path(folder).iterdir()
                         if p.is_file() and p.suffix.lower() == ".t3p"]
                if not paths:
                    raise ValueError("The chosen folder does not contain any .t3p files.")
                self._set_acquisition_selection(paths)
            except Exception as exc:
                self._show_error(str(exc))

    def _set_calibration_path(self, path: str, *, invalidate: bool = True):
        self.calibration_path = str(Path(path).resolve())
        self.calibration_label.setText(f"Calibration: {Path(path).name}")
        self.calibration_label.setToolTip(self.calibration_path)
        if invalidate:
            self._invalidate_reconstruction()

    def _choose_calibration(self):
        start_path = self.calibration_path or (
            DEFAULT_CALIBRATION_PATH if Path(DEFAULT_CALIBRATION_PATH).parent.is_dir() else ""
        )
        path, _ = QFileDialog.getOpenFileName(
            self, "Select detector calibration", start_path,
            "Detector XML calibration (*.xml);;All files (*)",
        )
        if path:
            self._set_calibration_path(path)

    def _choose_port_rois(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load IFM port ROI definitions", "", "JSON (*.json);;All files (*)")
        if not path:
            return
        try:
            rois = load_port_rois(path)
        except Exception as exc:
            self._show_error(str(exc)); return
        self.port_rois = rois
        self.localization_check.setChecked(True)
        self.roi_label.setText(f"{Path(path).name} — {'shared' if rois.shared else 'independent'} ROI layouts")
        self.roi_label.setToolTip(rois.path)
        self.port_panel.set_pending_rois(rois)
        self.occupancy_panel.set_pending_rois(rois)
        self.pnr_panel.set_pending_rois(rois)
        self.window_sweep_panel.set_pending_rois(rois)
        self.dead_time_panel.set_pending_rois(rois)
        self.detector_image.set_rois(rois)
        self.roi_size_panel.set_pending_rois(rois)
        self.spatial_spectrum_panel.set_pending_rois(rois)
        for pair_panel in self.pair_panels:
            pair_panel.set_pending_rois(rois)
        self.statusBar().showMessage("ROI definitions loaded. Reconstruct to capture boundary diagnostics.")

    def _clear_port_rois(self):
        self.port_rois = None
        self.roi_label.setText("No IFM ROI JSON selected")
        self.roi_label.setToolTip("")
        self.port_panel.set_pending_rois(None)
        self.occupancy_panel.set_pending_rois(None)
        self.pnr_panel.set_pending_rois(None)
        self.window_sweep_panel.set_pending_rois(None)
        self.dead_time_panel.set_pending_rois(None)
        self.detector_image.set_rois(None)
        self.roi_size_panel.set_pending_rois(None)
        self.spatial_spectrum_panel.set_pending_rois(None)
        for pair_panel in self.pair_panels:
            pair_panel.set_pending_rois(None)

    def _invalidate_reconstruction(self):
        self.processed_data = None
        self.qc = None
        self.plot_context = None
        for panel in self.plot_panels.values():
            panel.show_placeholder()
        self.localization_panel.set_data(None)
        self.port_panel.set_data(None)
        self.occupancy_panel.set_data(None)
        self.pnr_panel.set_data(None)
        self.window_sweep_panel.set_data(None)
        self.dead_time_panel.set_data(None)
        self.detector_image.set_data(None)
        self.roi_size_panel.set_data(None)
        self.spatial_spectrum_panel.set_data(None)
        for pair_panel in self.pair_panels:
            pair_panel.set_data(None)
        self._set_busy(False)

    def _read_timing_config(self) -> PhotonTimingConfig:
        text = self.timing_entries["edges"].text().strip()
        if ":" in text:
            parts = text.split(":")
            if len(parts) != 3:
                raise ValueError("Timing energy edges: use start:stop:step or comma-separated edges.")
            lo, hi, step = map(float, parts)
            if not all(np.isfinite(v) for v in (lo, hi, step)) or step <= 0 or hi <= lo:
                raise ValueError("Timing energy edges must be finite and increasing.")
            count = (hi - lo) / step
            if count > 256 or abs(count - round(count)) > 1e-8:
                raise ValueError("Timing energy range must contain an integer 1–256 bins.")
            edges = tuple(np.linspace(lo, hi, int(round(count)) + 1))
        else:
            edges = tuple(float(item.strip()) for item in text.split(","))
        return PhotonTimingConfig(
            start_s=self._number("time_start_s"), end_s=self._number("time_end_s"),
            energy_min_keV=self._number("energy_min_keV"),
            energy_max_keV=self._number("energy_max_keV"),
            energy_edges_keV=edges,
            histogram_step_ns=float(self.timing_entries["step"].text()),
            min_clusters_per_bin=int(self.timing_entries["minimum"].text()),
        )

    def _check_timing_selection(self):
        data = self.processed_data
        if data is not None and data.photon_timing is not None:
            if self._read_timing_config() != data.photon_timing.config:
                raise ValueError("The timing diagnostic limits/bins changed after "
                                 "reconstruction. Reconstruct again to capture "
                                 "matching timing diagnostics.")

    def _read_localization_config(self):
        e = self.localization_entries
        config = LocalizationConfig(
            start_s=self._number("time_start_s"), end_s=self._number("time_end_s"),
            energy_min_keV=self._number("energy_min_keV"), energy_max_keV=self._number("energy_max_keV"),
            thresholds_keV=tuple(float(v.strip()) for v in e["thresholds"].text().split(",")),
            margin_bin_keV=float(e["bin"].text()), margin_max_keV=float(e["max"].text()),
            map_threshold_keV=float(e["map"].text()), fraction_bins=int(e["fraction_bins"].text()),
            port_rois=self.port_rois,
            capture_port_occupancy=self.port_rois is not None and self.occupancy_check.isChecked(),
        )
        config.validate()
        return config

    def _start_processing(self):
        if self._running_thread is not None:
            return
        try:
            if not self.selected_t3p_files:
                raise ValueError("Select at least one .t3p acquisition.")
            if not self.calibration_path:
                raise ValueError("Choose an XML calibration file.")
            charge_window = self._number("charge_window_ns")
            maximum_span = self._number("maximum_span_ns")
            if charge_window <= 0 or maximum_span < charge_window:
                raise ValueError("Charge window must be positive and maximum span >= charge window.")
            mode = self.timeline_mode.currentData()
            timing_config = self._read_timing_config() if self.timing_check.isChecked() else None
            if timing_config is not None:
                timing_config.validate(maximum_span)
            if self.port_rois is not None and not self.localization_check.isChecked():
                raise ValueError("Enable localization capture or clear the ROI selection before reconstruction.")
            localization_config = self._read_localization_config() if self.localization_check.isChecked() else None
            workers = self.cpu_spin.value() or None
            folder = self.folder_path
            files = tuple(self.selected_t3p_files)
            calibration = self.calibration_path
            threshold_fallback = self.threshold_fallback.isChecked()
        except Exception as exc:
            self._show_error(str(exc))
            return

        self._invalidate_reconstruction()

        def work(progress):
            return process_dataset(
                folder, calibration, charge_window, maximum_span,
                progress_callback=progress, cpu_workers=workers, selected_files=files,
                timeline_mode=mode, use_threshold_fallback=threshold_fallback,
                photon_timing_config=timing_config, localization_config=localization_config,
            )

        self._run_in_background(work, self._on_reconstructed, "Reconstructing photons…")

    def _run_in_background(self, callback, on_success, title):
        """Qt worker thread, with all widget changes executed on the GUI thread."""
        thread = QThread(self)
        worker = BackgroundTask(callback)
        worker.moveToThread(thread)
        self._running_thread = thread
        self._running_worker = worker
        self._set_busy(True)
        self.statusBar().showMessage(title)
        thread.started.connect(worker.run)
        worker.progress.connect(self.statusBar().showMessage)
        worker.succeeded.connect(on_success)
        worker.failed.connect(self._on_task_failed)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(self._on_task_finished)
        thread.finished.connect(thread.deleteLater)
        thread.start()

    def _on_task_failed(self, traceback_text):
        self._set_summary(traceback_text)
        self.statusBar().showMessage("Operation failed — see the summary for details")
        QMessageBox.critical(self, "IFM Preprocessor", "Operation failed. "
                             "See the summary panel for full details.")

    def _on_task_finished(self):
        self._running_worker = None
        self._running_thread = None
        self._set_busy(False)

    def _on_reconstructed(self, data):
        self.processed_data = data
        self._cluster_size_counts = None
        self.spectrum_controls.reset_sizes()
        self.qc = None
        self.localization_panel.set_data(data)
        self.port_panel.set_data(data)
        self.occupancy_panel.set_data(data)
        self.pnr_panel.set_data(data)
        self.window_sweep_panel.set_data(data)
        self.dead_time_panel.set_data(data)
        self.detector_image.set_data(data)
        self.roi_size_panel.set_data(data)
        self.spatial_spectrum_panel.set_data(data)
        for pair_panel in self.pair_panels:
            pair_panel.set_data(data)
        if len(data.toa_s) == 0:
            self._show_error("Reconstruction produced no photon events.")
            return
        if data.photon_timing is not None:
            start_s = data.photon_timing.config.start_s
            end_s = data.photon_timing.config.end_s
        elif data.localization is not None:
            start_s = data.localization.config.start_s
            end_s = data.localization.config.end_s
        elif data.timeline_mode == "contiguous" and len(data.active_window_ends_s):
            start_s = 0.0
            end_s = float(data.active_window_ends_s[-1])
        else:
            start_s = float(data.toa_s[0])
            end_s = float(data.toa_s[-1])
        self._put_field("time_start_s", repr(start_s) if data.localization is not None else f"{start_s:.12g}")
        self._put_field("time_end_s", repr(end_s) if data.localization is not None else f"{end_s:.12g}")
        self._render_preview()
        warnings = [f"{meta['filename']}: {warning}"
                    for meta in data.acquisition_metadata
                    for warning in meta["diagnostics"]["warnings"]]
        if warnings:
            QMessageBox.warning(self, "Detector timing review", "\n".join(warnings))

    def _read_qc_inputs(self):
        if self.processed_data is None:
            raise ValueError("Reconstruct a dataset first.")
        start = self._number("time_start_s")
        end = self._number("time_end_s")
        timeline_bin = self._number("timeline_bin_s")
        energy_min = self._number("energy_min_keV")
        energy_max = self._number("energy_max_keV")
        energy_bin = self._number("energy_bin_width_keV")
        dt_bin = self._number("neighbor_dt_bin_width_ns")
        validate_energy_bounds(energy_min, energy_max)
        plot_histogram_edges(energy_min, energy_max, energy_bin, "Energy spectrum")
        plot_histogram_edges(0.0, NEIGHBOR_DT_MAX_NS, dt_bin, "Time-walk")
        if timeline_bin <= 0:
            raise ValueError("Timeline bin width must be positive.")
        data = self.processed_data
        min_bound = 0.0 if data.timeline_mode == "contiguous" else float(data.toa_s[0])
        max_bound = (float(data.active_window_ends_s[-1])
                     if data.timeline_mode == "contiguous" and len(data.active_window_ends_s)
                     else float(data.toa_s[-1]))
        if data.photon_timing is None and data.localization is None and (start < min_bound or end > max_bound):
            start = max(start, min_bound)
            end = min(end, max_bound)
            self._put_field("time_start_s", f"{start:.12g}")
            self._put_field("time_end_s", f"{end:.12g}")
        if end <= start:
            raise ValueError("End time must be greater than start time.")
        return (start, end, timeline_bin, energy_min, energy_max, energy_bin, dt_bin)

    def _render_preview(self):
        if self.processed_data is None:
            return
        try:
            start, end, timeline_bin, energy_min, energy_max, energy_bin, dt_bin = self._read_qc_inputs()
            qc = compute_qc(
                self.processed_data, start, end, timeline_bin, energy_min, energy_max,
                energy_bin_width_keV=energy_bin, neighbor_dt_bin_width_ns=dt_bin,
            )
            exact = exact_cluster_spectra(self.processed_data, qc, self._cluster_size_counts)
            qc['exact_cluster_spectra'] = exact
            self._cluster_size_counts = exact['dataset_counts']
        except Exception as exc:
            self._show_error(str(exc))
            return
        self.qc = qc
        self.plot_context = dict(
            start_s=start, end_s=end, timeline_bin_s=timeline_bin,
            energy_min_keV=energy_min, energy_max_keV=energy_max,
            energy_bin_width_keV=energy_bin, dt_bin_width_ns=dt_bin,
        )
        self.spectrum_controls.set_spectra(exact)
        for panel in self.plot_panels.values():
            self._draw_panel(panel)
        self.localization_panel.update_selection(self.plot_context)
        self.port_panel.update_selection(self.plot_context)
        self.occupancy_panel.update_selection(self.plot_context)
        self.pnr_panel.update_selection(self.plot_context)
        self.window_sweep_panel.update_selection(self.plot_context)
        self.dead_time_panel.update_selection(self.plot_context)
        self.roi_size_panel.update_selection(self.plot_context)
        self.spatial_spectrum_panel.update_selection(self.plot_context, qc["hit_map"])
        for pair_panel in self.pair_panels:
            pair_panel.update_selection(self.plot_context)
        self._summarize_qc()
        self.statusBar().showMessage("QC plots updated — display curves can be changed freely")

    def _shown_curves(self) -> set[str]:
        return self.spectrum_controls.shown_curves()

    def _draw_panel(self, panel: PlotPanel):
        if self.qc is None:
            return
        panel.render(self.qc, self.processed_data, self.plot_context,
                     self._shown_curves(), self.plot_styles[panel.kind],
                     log_energy_counts=self.spectrum_controls.log.isChecked())

    def _redraw_energy_only(self):
        """Curve toggles only redraw existing count arrays, without rebinning."""
        if self.qc is not None:
            self._draw_panel(self.plot_panels["energy"])

    def _summarize_qc(self):
        data, qc, context = self.processed_data, self.qc, self.plot_context
        singlets = int(np.count_nonzero(data.cluster_size == 1))
        doublets = int(np.count_nonzero(data.cluster_size == 2))
        multiplets = int(np.count_nonzero(data.cluster_size >= 3))
        uncalibrated = int(np.count_nonzero(data.bad_energy_pixels > 0))
        lines = [
            "--- RECONSTRUCTION ---",
            f"Acquisition alignment: {data.timeline_mode}",
            f"Raw pixel events: {data.raw_pixel_events:,}",
            f"Reconstructed photons: {len(data.toa_s):,}",
            f"1-hit / 2-hit / 3+ hits: {singlets:,} / {doublets:,} / {multiplets:,}",
            f"Largest cluster (constituent hits): {qc['exact_cluster_spectra']['largest_dataset_size']}",
            f"Charge window / maximum span: {data.charge_window_ns:g} / {data.maximum_span_ns:g} ns",
            f"Recommended 99.5% knee: {data.recommended_charge_window_ns:g} ns",
            f"Clusters with uncalibrated pixels: {uncalibrated:,}",
            f"Span-rejected links: {data.span_rejected_links:,}",
            f"Raw parsing and clock unwrap: {data.t3p_seconds:.3f} s",
            f"Calibration and clustering: {data.reconstruction_seconds:.3f} s",
            "",
            "--- PLOT / EXPORT SELECTION ---",
            f"Time: {context['start_s']:.9g}–{context['end_s']:.9g} s",
            f"Energy: {context['energy_min_keV']:g}–{context['energy_max_keV']:g} keV",
            f"Photons in time window: {qc['time_window_photons']:,}",
            f"Uncalibrated photons excluded: {qc['invalid_energy_photons']:,}",
            f"Out-of-range photons excluded: {qc['out_of_range_photons']:,}",
            f"Photons selected for export: {qc['selected_photons']:,}",
            f"Spectrum / time-walk bins: {context['energy_bin_width_keV']:g} keV / "
            f"{context['dt_bin_width_ns']:g} ns",
        ]
        audit = summarize_calibration_audits(data.acquisition_metadata)
        if audit is not None:
            def percent(n, d):
                return f"{100*n/d:.4f}%" if d else "n/a"
            lines.extend([
                "", "--- PIXEL CALIBRATION (all processed hits) ---",
                f"Input records: {audit['input_records']:,}",
                f"Skipped geometry / nonpositive ToT: {audit['skipped_geometry']:,} / {audit['skipped_nonpositive_tot']:,}",
                f"Attempted / successful: {audit['attempted']:,} / {audit['successful']:,}",
                f"Failed: {audit['failed']:,} ({percent(audit['failed'], audit['attempted'])} of attempts)",
                f"Fallback assigned: {audit['fallback_assigned']:,} ({percent(audit['fallback_assigned'], audit['attempted'])} of attempts)",
                f"Unresolved failures: {audit['unresolved']:,}",
                f"Successful below nominal threshold: {audit['successful_below_threshold']:,} "
                f"({percent(audit['successful_below_threshold'], audit['successful_threshold_compared'])} of compared successes)",
                "", "--- QUADRATIC ROOT DIAGNOSTICS (pixel hits) ---",
                f"Zero a: {audit['zero_a']:,} ({percent(audit['zero_a'], audit['attempted'])} of attempts)",
                f"Negative a: {audit['negative_a']:,} ({percent(audit['negative_a'], audit['attempted'])} of attempts)",
                f"Nonfinite coefficients: {audit['nonfinite_coefficients']:,}",
                f"Nonfinite discriminant: {audit['nonfinite_discriminant']:,}",
                f"Negative discriminant: {audit['negative_discriminant']:,} ({percent(audit['negative_discriminant'], audit['attempted'])} of attempts)",
                f"Root pairs evaluated: {audit['root_pairs_evaluated']:,}",
                f"Nonfinite root(s): {audit['nonfinite_roots']:,}",
                f"Both roots positive: {audit['both_roots_positive']:,} ({percent(audit['both_roots_positive'], audit['root_pairs_evaluated'])} of evaluated pairs)",
                f"Both roots admissible: {audit['both_roots_admissible']:,} ({percent(audit['both_roots_admissible'], audit['root_pairs_evaluated'])} of evaluated pairs)",
                f"Both distinct roots admissible: {audit['both_distinct_roots_admissible']:,}",
                f"Neither root admissible: {audit['neither_root_admissible']:,} ({percent(audit['neither_root_admissible'], audit['root_pairs_evaluated'])} of evaluated pairs)",
                f"Zero discriminant: {audit['zero_discriminant']:,}",
                "Admissible = finite energy > max(0, t). Root flags overlap; not a partition.",
                "", "Per acquisition:",
            ])
            for row in data.acquisition_metadata:
                a = row.get("calibration_audit")
                if a is not None:
                    lines.append(f"{row['filename']}: {a['failed']:,} / {a['fallback_assigned']:,} / {a['successful_below_threshold']:,} "
                                 f"(threshold {a['nominal_threshold_keV']} keV; {a['threshold_source']})")
                    lines.append("  Counts above: failed / fallback / below threshold")
                    lines.append(f"  Attempts / root pairs: {a['attempted']:,} / {a['root_pairs_evaluated']:,}")
                    lines.append(f"  Zero a / negative a / negative discriminant: {a['zero_a']:,} / {a['negative_a']:,} / {a['negative_discriminant']:,}")
                    lines.append(f"  Both positive / both admissible / both distinct admissible / neither admissible: {a['both_roots_positive']:,} / {a['both_roots_admissible']:,} / {a['both_distinct_roots_admissible']:,} / {a['neither_root_admissible']:,}")
                    lines.append(f"  Nonfinite coefficients / discriminant / roots / zero discriminant: {a['nonfinite_coefficients']:,} / {a['nonfinite_discriminant']:,} / {a['nonfinite_roots']:,} / {a['zero_discriminant']:,}")
        if data.localization is not None:
            loc = data.localization
            totals, near = loc.state[:2]
            lines.extend(["", "--- LOCALIZATION (phase 1; captured cuts) ---",
                f"All / selected clusters: {int(totals[0,:,0].sum()):,} / {int(totals[1,:,0].sum()):,}",
                f"Distinct-pixel competitions: {int(totals[1,:,COMPETING].sum()):,}",
                f"Exact ties (distinct pixels): {int(near[1,:,0].sum()):,}",
                f"Repeated-pixel clusters: {int(totals[1,:,REPEAT].sum()):,}",
                "See Localization Diagnostics for threshold counts and plots."])
            if not loc.config.matches_selection(context['start_s'], context['end_s'], context['energy_min_keV'], context['energy_max_keV']):
                lines.append("WARNING: captured localization selection differs from current preview/export selection.")
            if loc.ports is not None:
                lines.extend(["", "--- IFM PORT BOUNDARY AMBIGUITY (phase 2; captured cuts) ---",
                    "See IFM Port Diagnostics for per-port counts, exact boundary ties and near-tie directions.",
                    "Out/in layouts are alternative selections, not additive."])
        self._set_summary("\n".join(lines))

    def _recluster_recommended(self):
        if self.processed_data is None:
            return
        self._put_field("charge_window_ns", f"{self.processed_data.recommended_charge_window_ns:.12g}")
        self._start_processing()

    def _open_timing_diagnostics(self):
        if self.processed_data is None or self.processed_data.photon_timing is None:
            return
        try:
            self._check_timing_selection()
            dialog = PhotonTimingDialog(self.processed_data, self)
        except Exception as exc:
            self._show_error(str(exc))
            return
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.show()
        self._timing_dialogs.append(dialog)
        dialog.destroyed.connect(lambda: self._timing_dialogs.remove(dialog)
                                 if dialog in self._timing_dialogs else None)

    def _choose_export_path(self):
        if self._running_thread is not None or self.processed_data is None:
            return
        try:
            selection = self._read_qc_inputs()
            self._check_timing_selection()
        except Exception as exc:
            self._show_error(str(exc))
            return
        loc = self.processed_data.localization
        if loc is not None and not loc.config.matches_selection(selection[0], selection[1], selection[3], selection[4]):
            QMessageBox.warning(self, "Localization selection mismatch",
                "The captured localization diagnostics do not describe the current export cuts. "
                "The HDF5 export will use the current cuts. Reconstruct with these cuts for matching diagnostics.")
        label = self.entries["dataset_label"].text().strip() or "IFM dataset"
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", label).strip("_") or "ifm"
        suggested = str(Path(self.folder_path) / f"{safe}_parsed.h5")
        path, _ = QFileDialog.getSaveFileName(
            self, "Export reconstructed photon dataset", suggested,
            "HDF5 files (*.h5);;All files (*)",
        )
        if not path:
            return
        data = self.processed_data

        def work(progress):
            result = export_processed_hdf5(
                path, data, label, *selection, progress_callback=progress,
            )
            if data.photon_timing is not None:
                try:
                    report_path = path + ".photon_timing_diagnostics.json"
                    export_photon_timing_report(report_path, data)
                    result["photon_timing_report_path"] = report_path
                except Exception as exc:
                    result["photon_timing_report_error"] = str(exc)
            return result

        self._run_in_background(work, self._on_exported, "Writing HDF5 export…")

    def _choose_qa_path(self):
        """Save completed diagnostics, not new reconstructions or corrections."""
        if self._running_thread is not None or self.processed_data is None:
            return
        try:
            start, end, _, emin, emax, _, _ = self._read_qc_inputs()
            context = dict(start_s=start, end_s=end, energy_min_keV=emin, energy_max_keV=emax)
        except Exception as exc:
            self._show_error(str(exc)); return
        label = self.entries["dataset_label"].text().strip() or "IFM dataset"
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", label).strip("_") or "ifm"
        path, _ = QFileDialog.getSaveFileName(self, "Save consolidated scientific QA report",
            str(Path(self.folder_path) / f"{safe}_photon_reconstruction_diagnostics.json"),
            "JSON files (*.json)")
        if not path:
            return
        data, rois = self.processed_data, self.port_rois
        completed = dict(port_occupancy=self.occupancy_panel.report,
            merging=self.pnr_panel.report, charge_window=self.window_sweep_panel.report,
            dead_time=self.dead_time_panel.report, roi_size=self.roi_size_panel.report,
            pixel_recovery=self.dead_time_panel.pixel.report,
            raw_adjacent_pairs=self.raw_pairs.report, photon_pairs=self.photon_pairs.report)

        def work(progress):
            report = build_report(data, context, dataset_label=label, rois=rois,
                                  completed=completed, progress=progress)
            progress("Writing consolidated QA JSON…")
            saved = save_report(path, report)
            return saved, {k: v['status'] for k, v in report['diagnostics'].items()}

        self._run_in_background(work, self._on_qa_saved, "Preparing consolidated QA report…")

    def _on_qa_saved(self, result):
        path, statuses = result
        details = "\n".join(f"{k}: {v}" for k, v in statuses.items())
        self.statusBar().showMessage("Consolidated QA report saved")
        QMessageBox.information(self, "QA report saved", f"{path}\n\n{details}\n\nAvailable does not mean physically validated.")

    def _on_exported(self, result):
        message = (
            f"Saved: {result['output_path']}\n\n"
            f"Photons exported: {result['exported_photons']:,} "
            f"of {result['time_window_photons']:,} in the selected time window\n"
            f"Active detector exposure: {result['configured_exposure_s']:.6g} s\n"
            f"File size: {result['file_size_bytes'] / 1024 ** 3:.3f} GiB\n"
            f"Export time: {result['export_seconds']:.3f} s"
        )
        if result.get("photon_timing_report_path"):
            message += "\nDiagnostics: " + result["photon_timing_report_path"]
        if result.get("photon_timing_report_error"):
            message += "\nDiagnostics report failed: " + result["photon_timing_report_error"]
        self.statusBar().showMessage("HDF5 export completed")
        QMessageBox.information(self, "Export complete", message)


    def _set_busy(self, busy: bool):
        for button in (self.files_button, self.folder_button, self.calibration_button,
                       self.process_button, self.roi_button, self.roi_clear):
            button.setEnabled(not busy)
        for control in list(self.entries.values()) + list(self.timing_entries.values()) + list(self.localization_entries.values()) + [
            self.timeline_mode, self.threshold_fallback, self.cpu_spin, self.timing_check, self.localization_check, self.occupancy_check,
        ]:
            control.setEnabled(not busy)
        self.spectrum_controls.setEnabled(not busy)
        available = self.processed_data is not None and not busy
        self.preview_button.setEnabled(available)
        self.export_button.setEnabled(available)
        self.qa_button.setEnabled(available)
        self.recommended_button.setEnabled(available)
        self.timing_button.setEnabled(
            available and self.processed_data.photon_timing is not None
        )
        self.occupancy_panel.set_busy(busy)
        self.pnr_panel.set_busy(busy)
        self.window_sweep_panel.set_busy(busy)
        self.dead_time_panel.set_busy(busy)
        self.detector_image.set_busy(busy)
        self.roi_size_panel.set_busy(busy)
        self.spatial_spectrum_panel.set_busy(busy)
        for pair_panel in self.pair_panels:
            pair_panel.set_busy(busy)
        if busy:
            self.progress_bar.setRange(0, 0)
            self.progress_bar.show()
        else:
            self.progress_bar.setRange(0, 1)
            self.progress_bar.setValue(0)
            self.progress_bar.hide()

    def _show_error(self, message):
        QMessageBox.warning(self, "IFM Preprocessor", message)
        self.statusBar().showMessage(message)

    def closeEvent(self, event):
        if self._running_thread is not None:
            QMessageBox.information(self, "Processing in progress",
                                    "Wait for the current reconstruction or export to finish "
                                    "before closing the application.")
            event.ignore()
            return
        super().closeEvent(event)
