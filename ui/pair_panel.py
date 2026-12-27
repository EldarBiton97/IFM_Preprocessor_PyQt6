"""Shared controls for selected raw neighbors and reconstructed photon pairs."""
from __future__ import annotations

from pathlib import Path
from threading import Event

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout,
    QLabel, QLineEdit, QListWidget, QListWidgetItem, QMessageBox, QPlainTextEdit,
    QPushButton, QScrollArea, QSplitter, QTabWidget, QVBoxLayout, QWidget,
)

from analysis.pair_timing import (CLASSIFICATION, DETECTOR, POPULATIONS, RAW_WARNING,
                                  PHOTON_WARNING, PairConfig, pair_report)
from analysis.spatial_spectra import Region, union_region
from analysis.timing_diagnostics import NEIGHBOR_DT_MAX_NS, NEIGHBOR_DT_FINE_STEP_NS
from data_export.pair_export import save_pairs
from ui.pair_plot import MODES, draw_pairs, draw_output_ratio, output_rows
from ui.blocked_arm_panel import BlockedArmPanel
from ui.diagnostic_controls import fields as make_fields, number, export_table
from analysis.port_correlation import CrossPorts
from ui.plot_widget import PlotWidget


def note(text):
    label = QLabel(text)
    label.setWordWrap(True)
    return label


def checked_items(widget):
    return [widget.item(i).text() for i in range(widget.count())
            if widget.item(i).checkState() == Qt.CheckState.Checked]


def add_choice(widget, label, checked=False, hint=""):
    item = QListWidgetItem(label)
    item.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
    item.setToolTip(hint)
    widget.addItem(item)


class PairRegions(QWidget):
    """One explicit layout at a time, with deduplicated rectangular unions."""

    def __init__(self, raw, invalidate):
        super().__init__()
        self.invalidate = invalidate
        self.rois = None
        self.custom = []
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        self.layout_choice = QComboBox()
        self.layout_choice.addItems(("Object Out", "Object In"))
        self.layout_choice.setPlaceholderText("Choose Object Out / In")
        v.addWidget(self.layout_choice)
        self.region_inputs = QWidget()
        v.addWidget(self.region_inputs)
        v = QVBoxLayout(self.region_inputs)
        v.setContentsMargins(0, 0, 0, 0)
        v.addWidget(note("Check regions to compare." if raw else
                         "Both photons must be in the union of checked regions."))
        self.list = QListWidget()
        self.list.setMinimumHeight(148)
        self.list.itemChanged.connect(invalidate)
        v.addWidget(self.list)
        row = QHBoxLayout()
        clear = QPushButton("Uncheck all")
        clear.clicked.connect(self.uncheck)
        reset = QPushButton("Remove custom ROIs")
        reset.clicked.connect(self.reset)
        row.addWidget(clear)
        row.addWidget(reset)
        v.addLayout(row)
        row = QHBoxLayout()
        self.rect = QLineEdit()
        self.rect.setPlaceholderText("x0,x1,y0,y1 (upper exclusive)")
        add = QPushButton("Add ROI")
        add.clicked.connect(self.add_rectangle)
        row.addWidget(self.rect)
        row.addWidget(add)
        v.addLayout(row)
        self.combine = QComboBox()
        self.combine.addItems(("Separate distributions", "Checked union only", "Separate + union"))
        if raw:
            v.addWidget(self.combine)
            self.combine.currentIndexChanged.connect(invalidate)
        else:
            self.combine.hide()
            self.combine.setCurrentIndex(1)
        self.layout_choice.currentIndexChanged.connect(self.rebuild)

    def set_rois(self, rois):
        self.rois = rois
        self.layout_choice.setEnabled(rois is not None)
        self.layout_choice.setCurrentIndex(-1 if rois and not rois.shared else 0)
        self.rebuild()

    def rebuild(self, *_):
        self.regions = {DETECTOR.name: DETECTOR}
        k = self.layout_choice.currentIndex()
        if self.rois and k >= 0:
            boxes = self.rois.sets[k]
            groups = [(str(i), (i,)) for i in range(1, 7)]
            groups += [("2 + 5", (2, 5)), ("2–6", range(2, 7)), ("1–6", range(1, 7))]
            for title, ids in groups:
                bounds = tuple(boxes[i - 1] for i in ids)
                if None not in bounds:
                    name = f"{self.layout_choice.currentText()} · P{title}"
                    self.regions[name] = Region(name, bounds)
        self.regions.update({r.name: r for r in self.custom})
        self.list.blockSignals(True)
        self.list.clear()
        for name, region in self.regions.items():
            add_choice(self.list, name, region == DETECTOR, str(region.bounds))
        self.list.blockSignals(False)
        self.invalidate()

    def uncheck(self):
        self.list.blockSignals(True)
        for i in range(self.list.count()):
            self.list.item(i).setCheckState(Qt.CheckState.Unchecked)
        self.list.blockSignals(False)
        self.invalidate()

    def reset(self):
        self.custom.clear()
        self.rebuild()

    def add_rectangle(self):
        try:
            box = tuple(map(int, self.rect.text().split(",")))
            region = Region(f"ROI {box}", (box,))
            region.mask()
            if region.name in self.regions:
                raise ValueError("This rectangle is already available.")
        except ValueError as exc:
            QMessageBox.warning(self, "Custom region", str(exc))
            return
        self.custom.append(region)
        self.regions[region.name] = region
        add_choice(self.list, region.name, True)
        self.list.scrollToBottom()
        self.rect.clear()
        self.invalidate()

    def selection(self):
        regions = tuple(self.regions[name] for name in checked_items(self.list))
        if not regions:
            raise ValueError("Check at least one region.")
        mode = self.combine.currentIndex()
        if len(regions) == 1 or mode == 0:
            return regions
        if DETECTOR in regions:
            raise ValueError("Uncheck Entire detector before forming a restricted union.")
        name = " ∪ ".join(r.name for r in regions)
        union = union_region(name, regions)
        return (union,) if mode == 1 else (*regions, union)


class PairPanel(QWidget):
    def __init__(self, runner, raw=False, parent=None):
        super().__init__(parent)
        self.runner, self.raw = runner, raw
        self.data = self.context = self.report = self.stop = None
        self.busy = False
        outer = QVBoxLayout(self)
        self.status = note("")
        outer.addWidget(self.status)
        outer.addWidget(note(RAW_WARNING if raw else PHOTON_WARNING))
        split = QSplitter(Qt.Orientation.Horizontal)
        outer.addWidget(split, 1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        controls = QWidget()
        scroll.setWidget(controls)
        v = QVBoxLayout(controls)
        split.addWidget(scroll)
        self.inputs = QWidget()
        fields = QVBoxLayout(self.inputs)
        fields.setContentsMargins(0, 0, 0, 0)
        self.acq = QComboBox()
        self.acq.setMinimumContentsLength(16)
        self.acq.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        fields.addWidget(self.acq)
        self.population = QComboBox()
        if raw:
            self.population.addItem("Both hits inside ROI", "both")
            self.population.addItem("At least one hit inside ROI", "either")
        else:
            self.population.addItem("Current energy selection", "selected")
            self.population.addItem("All clusters (incl. invalid energy)", "all")
            self.population.addItem("Valid only, no energy range", "valid")
        fields.addWidget(self.population)
        self.exclusive = QCheckBox("Exclusive signed ports + output D")
        if not raw:
            fields.addWidget(self.exclusive)
        self.regions = PairRegions(raw, self.invalidate)
        fields.addWidget(self.regions)
        if not raw:
            self.cross_inputs = QWidget()
            cross_form = QFormLayout(self.cross_inputs)
            cross_form.setContentsMargins(0, 0, 0, 0)
            self.cross_fields = make_fields(cross_form, (
                ("reference", "Reference port i", "2"),
                ("comparison", "Comparison port j", "5"),
                ("negative_ns", "Negative extent (ns)", "1000"),
                ("window_ns", "Full window T (ns)", "20"),
                ("integration_s", "D integration (s)", "10"),
                ("rate_block_s", "Rate block (s, 0 = file)", "0")), self.invalidate)
            cross_form.addRow(note("τ = tⱼ − tᵢ. Fixed windows T and centered ±T/2. "
                                    "Max delay sets positive extent. Log delay uses symmetric log."))
            fields.addWidget(self.cross_inputs)
            self.cross_inputs.hide()
            self.exclusive.toggled.connect(self.cross_inputs.setVisible)
            self.exclusive.toggled.connect(self.regions.region_inputs.setHidden)
            self.exclusive.toggled.connect(self.invalidate)
        form = QFormLayout()
        self.width = QLineEdit("2" if raw else str(NEIGHBOR_DT_FINE_STEP_NS))
        self.maximum = QLineEdit(str(NEIGHBOR_DT_MAX_NS) if raw else "1000")
        form.addRow("Bin width (ns)", self.width)
        form.addRow("Max delay (ns)", self.maximum)
        fields.addLayout(form)
        self.cost = note("")
        fields.addWidget(self.cost)
        v.addWidget(self.inputs)
        row = QHBoxLayout()
        self.run = QPushButton("Calculate raw pairs" if raw else "Calculate photon pairs")
        self.cancel = QPushButton("Cancel")
        row.addWidget(self.run)
        row.addWidget(self.cancel)
        v.addLayout(row)
        self.save = QPushButton("Save all series · JSON / CSV…")
        v.addWidget(self.save)
        v.addWidget(QLabel("Visible curves"))
        self.curves = QListWidget()
        self.curves.setMinimumHeight(158)
        v.addWidget(self.curves)
        self.mode = QComboBox()
        self.mode.addItems(MODES[:2] if raw else MODES)
        v.addWidget(self.mode)
        self.overlay = QCheckBox("Overlay independent Poisson")
        if not raw:
            v.addWidget(self.overlay)
        row = QHBoxLayout()
        self.log_x = QCheckBox("Log delay")
        self.log_y = QCheckBox("Log y")
        self.log_y.setChecked(True)
        row.addWidget(self.log_x)
        row.addWidget(self.log_y)
        v.addLayout(row)
        self.active_window = QCheckBox("Active charge-sharing window")
        self.second = QCheckBox("Global recommended window" if raw else "Maximum cluster span")
        for w in (self.active_window, self.second):
            w.setChecked(True)
            v.addWidget(w)
        self.reference = QCheckBox("Reference (ns)")
        self.ref_value = QDoubleSpinBox()
        self.ref_value.setDecimals(4)
        self.ref_value.setRange(.0001, 1_000_000)
        self.ref_value.setValue(20)
        if not raw:
            row = QHBoxLayout()
            row.addWidget(self.reference)
            row.addWidget(self.ref_value)
            v.addLayout(row)
        v.addWidget(note("Log delay uses bin centers. Log y hides zeros. Legend counts exact ties. "
                         "A 1.5625 ns tick does not establish two-photon resolution."))
        v.addStretch()
        tabs = QTabWidget()
        self.plot = PlotWidget(redraw=self.draw)
        self.summary = QPlainTextEdit()
        self.summary.setReadOnly(True)
        tabs.addTab(self.plot, "Pair delays")
        tabs.addTab(self.summary, "Counts and interpretation")
        if not raw:
            self.ratio = PlotWidget(redraw=self.draw_ratio)
            self.save_ratio = QPushButton("Export D time bins…")
            self.save_ratio.clicked.connect(lambda: export_table(
                self, self.runner, "output_ratio", self.report, output_rows))
            self.ratio.layout().addWidget(self.save_ratio)
            tabs.addTab(self.ratio, "Output D")
            self.blocked = BlockedArmPanel(runner)
            tabs.addTab(self.blocked, "Blocked arm · model")
        split.addWidget(tabs)
        split.setSizes([345, 800])
        split.setStretchFactor(1, 1)
        self.run.clicked.connect(self.calculate)
        self.cancel.clicked.connect(self.request_stop)
        self.save.clicked.connect(self.export)
        for w in (self.width, self.maximum):
            w.textChanged.connect(self.invalidate)
        for w in (self.acq, self.population):
            w.currentIndexChanged.connect(self.invalidate)
        for w in (self.log_x, self.log_y, self.active_window, self.second, self.overlay, self.reference):
            w.toggled.connect(self.draw)
        self.ref_value.valueChanged.connect(self.draw)
        self.mode.currentIndexChanged.connect(self.change_mode)
        self.curves.itemChanged.connect(self.draw)
        self.set_pending_rois(None)

    def set_pending_rois(self, rois):
        self.regions.set_rois(rois)

    def set_data(self, data):
        self.data, self.context = data, None
        self.acq.blockSignals(True)
        self.acq.clear()
        self.acq.addItem("All acquisitions", None)
        if data is not None:
            for i, path in enumerate(data.t3p_files):
                self.acq.addItem(Path(path).name, i)
        self.acq.blockSignals(False)
        self.invalidate()

    def update_selection(self, context):
        cuts = {k: context[k] for k in ("start_s", "end_s", "energy_min_keV", "energy_max_keV")}
        if cuts != self.context:
            self.context = cuts
            self.invalidate()

    def set_busy(self, busy):
        self.busy = busy
        if not busy:
            self.stop = None
        self.inputs.setEnabled(not busy)
        if not self.raw:
            self.blocked.setEnabled(not busy)
            self.ratio.setEnabled(not busy)
        self.refresh()

    def refresh(self):
        ready = self.data is not None and self.context is not None
        self.run.setEnabled(ready and not self.busy)
        self.cancel.setEnabled(self.stop is not None and not self.stop.is_set())
        self.save.setEnabled(self.report is not None and not self.busy)
        msg = "Reconstruct and refresh QC to set the time interval."
        if ready:
            c = self.context
            msg = f"Refreshed time {c['start_s']:.12g}–{c['end_s']:.12g} s · "
            pop = "raw" if self.raw else self.population.currentData()
            msg += POPULATIONS[pop]
            if pop == "selected":
                msg += f" ({c['energy_min_keV']:g}–{c['energy_max_keV']:g} keV)"
            rois = self.regions.rois
            msg += " · " + (Path(rois.path).name if rois else "No port JSON loaded")
            if self.report and not self.raw and not self.report["poisson"]["available"]:
                msg += " · Poisson unavailable (see counts)"
        self.status.setText(msg)

    def invalidate(self, *_):
        self.report = None
        self.curves.clear()
        if not self.raw:
            self.draw_ratio()
            self.mode.setItemText(2, "g² · Observed / expected" if self.exclusive.isChecked() else MODES[2])
        self.mode.setCurrentIndex(0)
        if not self.raw:
            self.mode.model().item(2).setEnabled(False)
        self.overlay.setEnabled(False)
        self.summary.setPlainText("Calculate to see counts and rates.\n\n" +
                                  (RAW_WARNING if self.raw else CLASSIFICATION))
        try:
            long_range = float(self.maximum.text()) >= 10_000
        except ValueError:
            long_range = False
        self.cost.setText(("Rereads and sorts one raw file at a time. " if self.raw else "") +
                          ("Long delays can be expensive at high flux. Try a short time cut first."
                           if long_range else "Up to 20,000 bins. Cancel between reads or scan blocks."))
        self.refresh()
        self.draw()

    def calculate(self):
        if self.busy or self.context is None:
            return
        try:
            cross = None
            if self.exclusive.isChecked():
                cross = CrossPorts(**{k: (int if k in ("reference", "comparison") else float)(w.text())
                                      for k, w in self.cross_fields.items()})
            regions = () if cross else self.regions.selection()
            choice = self.population.currentData()
            cfg = PairConfig(**self.context, population="raw" if self.raw else choice,
                             boundary=choice if self.raw else "both",
                             layout=self.regions.layout_choice.currentIndex(),
                             bin_ns=float(self.width.text()), maximum_ns=float(self.maximum.text()),
                             acquisition=self.acq.currentData())
            cfg.edges()
            if cross:
                cross.edges(cfg)
                rois = self.regions.rois
                if not rois or any(rois.sets[cfg.layout][p-1] is None
                                   for p in (cross.reference, cross.comparison)):
                    raise ValueError("Load port JSON with both chosen ports defined.")
        except ValueError as exc:
            QMessageBox.warning(self, "Pair timing", str(exc))
            return
        self.invalidate()
        data, rois = self.data, self.regions.rois
        self.stop = stop = Event()

        def work(progress):
            try:
                return pair_report(data, cfg, regions, rois, progress, stop.is_set, cross)
            except InterruptedError:
                return None

        self.runner(work, self.finished, "Computing delay histograms…")

    def request_stop(self):
        if self.stop is not None:
            self.stop.set()
            self.cancel.setEnabled(False)
            self.window_status("Cancelling after the current read or scan block…")

    def window_status(self, text):
        if hasattr(self.window(), "statusBar"):
            self.window().statusBar().showMessage(text)

    def finished(self, report):
        if report is None or (self.stop and self.stop.is_set()):
            self.window_status("Pair calculation cancelled")
            return
        self.report = report
        available = not self.raw and report["poisson"]["available"]
        if not self.raw:
            self.mode.model().item(2).setEnabled(available)
        self.overlay.setEnabled(available)
        self.curves.blockSignals(True)
        lines = [report["population"], report["boundary"], report["pairing"],
                 report["classification"], report["normalization"], *report["warnings"]]
        if not self.raw:
            lines.append(report["poisson"]["model"])
        if "companions" in report:
            self.draw_ratio()
            t = report["settings"]["cross"]["window_ns"]
            lines.extend([f"Full width {t:g} ns · centered ±{t/2:g} ns", report["coincidence"],
                          report["output_definition"]])
            for name, result in [("Combined", report), *((a["filename"], a)
                                                        for a in report["acquisitions"])]:
                for mode, q in result["companions"].items():
                    lines.append(f"{name} · {mode} · {q['pairs']:,} pairs · "
                                 f"{q['with_companion']:,}/{q['references']:,} accompanied · "
                                 f"P = {number(q['probability'])}")
                d = result.get("output_ratio")
                if d:
                    lines.append(f"{name} · P2/5/3/6 counts {d['P2']}/{d['P5']}/{d['P3']}/{d['P6']} · "
                                 f"D = {number(d['D'])} · σ ≈ {number(d['counting_sigma'])}")
        for r in report["regions"]:
            rate = r["rate_hz"]
            lines.append(f"{r['name']} · {r['count']:,} inputs · " +
                         (f"{rate:.7g} Hz" if rate is not None else "rate unavailable"))
        for a in report["acquisitions"]:
            lines.append(f"{a['filename']} · {a['in_time_cut']:,} in time cut · "
                         f"selected exposure (s) {a['selected_exposure_s']}")
            if not self.raw:
                scope = "Defined ports" if "companions" in report else "Inside"
                lines.append(f"{scope} before energy {a['in_region_before_energy']:,}, "
                             f"invalid {a['invalid_in_region']:,}, valid outside range "
                             f"{a['valid_outside_energy_range']:,}")
        for row in report["series"]:
            name = row["name"]
            if row["unavailable_reason"]:
                lines.append(f"{name} unavailable · {row['unavailable_reason']}")
                continue
            add_choice(self.curves, name, True)
            lines.append(f"{name} · {row['measured'].sum():,} pairs, "
                         f"{row['zero_delay_pairs']:,} at zero delay")
        self.curves.blockSignals(False)
        self.summary.setPlainText("\n\n".join(lines))
        self.refresh()
        self.draw()
        self.window_status("Pair histograms ready")

    def change_mode(self, *_):
        if not self.raw and self.report is not None:
            self.overlay.setEnabled(self.mode.currentIndex() != 2 and self.report["poisson"]["available"])
        self.draw()

    def draw_ratio(self):
        r = self.report if self.report and "companions" in self.report else None
        self.save_ratio.setEnabled(bool(r and r["output_ratio"]))
        draw_output_ratio(self.ratio.axes(1, 1)[0], r)
        self.ratio.done()

    def draw(self, *_):
        self.plot.select_view(self.exclusive.isChecked())
        ax = self.plot.axes(1, 1)[0]
        if self.report is None:
            ax.text(.5, .5, "Select regions and calculate pair delays.", transform=ax.transAxes,
                    ha="center", va="center")
            ax.set_axis_off()
        else:
            r = self.report
            markers = []
            if self.active_window.isChecked():
                markers.append(("Active window", r["charge_window_ns"], "#e74c3c", "-"))
            if self.second.isChecked():
                if self.raw:
                    markers.append(("Global knee", r["recommended_charge_window_ns"], "#16a34a", "--"))
                else:
                    markers.append(("Maximum span", r["maximum_span_ns"], "#16a34a", "--"))
            if not self.raw and self.reference.isChecked():
                markers.append(("Reference", self.ref_value.value(), "0.35", ":"))
            draw_pairs(ax, r, checked_items(self.curves), self.mode.currentIndex(),
                       self.overlay.isChecked(), self.log_x.isChecked(), self.log_y.isChecked(), markers)
        self.plot.done()

    def export(self):
        if self.report is None or self.busy:
            return
        default = "raw_adjacent_pairs" if self.raw else "photon_pairs"
        if "companions" in self.report:
            default = "signed_ports"
        path, kind = QFileDialog.getSaveFileName(self, "Save aggregate delays", default,
                                                 "JSON (*.json);;CSV (*.csv)")
        if not path:
            return
        if not Path(path).suffix:
            path += ".csv" if "csv" in kind else ".json"
        report = dict(self.report, display=dict(
            mode=self.mode.currentText(), visible=checked_items(self.curves),
            log_delay=self.log_x.isChecked(), log_y=self.log_y.isChecked(),
            active_window=self.active_window.isChecked(), knee_or_span=self.second.isChecked(),
            reference_ns=self.ref_value.value() if self.reference.isChecked() else None,
            poisson_overlay=self.overlay.isEnabled() and self.overlay.isChecked()
            and self.mode.currentIndex() != 2))
        self.runner(lambda progress: save_pairs(path, report),
                    lambda saved: self.window_status(f"Saved pair report · {saved}"),
                    "Saving aggregate pair data…")
