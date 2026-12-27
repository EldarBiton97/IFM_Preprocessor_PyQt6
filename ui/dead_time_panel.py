"""Physical loading, spot and pixel diagnostics on the shared background worker."""

from pathlib import Path
from threading import Event

import numpy as np
from matplotlib.colors import LogNorm
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from analysis.dead_time_diagnostics import DeadTimeConfig, dead_time_report
from analysis.pixel_recovery import pixel_report
from analysis.spot_stability import SpotConfig
from ui.diagnostic_controls import export_table, fields, summary_box
from ui.loading_panel import ComparisonView, LoadingView, connect_map
from ui.plot_widget import PlotWidget


class DeadTimePanel(QWidget):
    def __init__(self, runner, parent=None):
        super().__init__(parent)
        self.runner = runner
        self.data = self.context = self.rois = self.report = self.stop = None
        self.busy = False
        outer = QVBoxLayout(self)
        self.status = QLabel()
        self.status.setWordWrap(True)
        outer.addWidget(self.status)
        split = QSplitter()
        outer.addWidget(split, 1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        controls = QWidget()
        scroll.setWidget(controls)
        split.addWidget(scroll)
        left = QVBoxLayout(controls)
        self.inputs = QWidget()
        left.addWidget(self.inputs)
        v = QVBoxLayout(self.inputs)
        v.setContentsMargins(0, 0, 0, 0)
        self.acq = QComboBox()
        self.acq.addItem("All acquisitions", None)
        v.addWidget(self.acq)
        form = QFormLayout()
        self.fields = fields(
            form,
            (
                ("overhead_ns", "Fixed overhead (ns)", "475"),
                ("tot_tick_ns", "Raw ToT tick (ns)", "25"),
                ("gap_bin_ns", "Gap bin (ns)", "25"),
                ("gap_max_ns", "Gap maximum (ns)", "10000"),
                ("tolerance_ns", "Flag tolerance (ns)", "3.125"),
            ),
            self.invalidate,
        )
        self.segment = fields(form, (("seconds", "Segment (s, 0 = file)", "10"),), self.invalidate)[
            "seconds"
        ]
        v.addLayout(form)
        self.layout_choice = QComboBox()
        self.layout_choice.addItems(("Maps only", "Maps + Object Out spots", "Maps + Object In spots"))
        v.addWidget(self.layout_choice)
        form = QFormLayout()
        self.margin = fields(form, (("margin", "Extra padding (px)", "0"),), self.clear_maps)["margin"]
        v.addLayout(form)
        self.photon = QComboBox()
        for label, key in (
            ("Photons · preview energy", "selected"),
            ("Photons · valid, no range", "valid"),
            ("Photons · all clusters", "all"),
        ):
            self.photon.addItem(label, key)
        v.addWidget(self.photon)
        self.run = QPushButton("Calculate raw hit diagnostics")
        self.run.clicked.connect(self.calculate)
        v.addWidget(self.run)
        self.save = QPushButton("Save report JSON…")
        self.save.clicked.connect(lambda: export_table(self, runner, "dead_time_diagnostics", self.report))
        v.addWidget(self.save)
        label = QLabel("Physical pixel · enter x,y, click a map or use a peak. Inspects current dataset.")
        label.setWordWrap(True)
        v.addWidget(label)
        form = QFormLayout()
        self.coords = fields(
            form,
            (("x", "Detector x", ""), ("y", "Detector y", ""), ("rate", "Optional trigger Hz", "")),
            self.clear_pixel,
        )
        v.addLayout(form)
        self.inspect = QPushButton("Inspect pixel · preview time")
        self.inspect.clicked.connect(lambda: self.calculate(pixel=True))
        v.addWidget(self.inspect)
        self.cancel = QPushButton("Cancel raw scan")
        self.cancel.clicked.connect(self.request_stop)
        left.addWidget(self.cancel)
        left.addStretch()
        self.tabs = QTabWidget()
        split.addWidget(self.tabs)
        split.setSizes([315, 860])
        split.setStretchFactor(1, 1)
        maps = QWidget()
        v = QVBoxLayout(maps)
        row = QHBoxLayout()
        v.addLayout(row)
        self.population = QComboBox()
        self.population.addItems(("Full raw exposure", "Preview time cut (no energy cut)"))
        self.kind = QComboBox()
        self.kind.addItems(
            (
                "Same-pixel inter-hit gaps",
                "Raw hit counts",
                "Raw hit rate",
                "Modeled busy fraction",
                "Busy-overlap flags",
                "Estimated lost pixel hits",
                "Model-eligible exposure",
            )
        )
        self.log = QCheckBox("Log count / color scale")
        self.log.setChecked(True)
        for w in (self.population, self.kind, self.log):
            row.addWidget(w)
        self.plot = PlotWidget((9, 5), redraw=self.draw)
        v.addWidget(self.plot)
        connect_map(self.plot, lambda: self.report and self.kind.currentIndex() > 0, self.pick)
        self.tabs.addTab(maps, "Plots")
        self.summary = summary_box()
        self.tabs.addTab(self.summary, "Counts / ports / model")
        self.spot = LoadingView(runner, self.pick)
        self.tabs.addTab(self.spot, "Spot stability")
        self.pixel = LoadingView(runner, self.pick, True)
        self.tabs.addTab(self.pixel, "Pixel recovery")
        self.comparison = ComparisonView(runner, self.pick)
        self.tabs.addTab(self.comparison, "Compare JSON")
        guide = summary_box()
        guide.setLineWrapMode(guide.LineWrapMode.WidgetWidth)
        guide.setPlainText(
            "Raw hits occupy electronics regardless of reconstructed photon energy. This diagnostic rereads original T3P data using the unchanged reader. All configured exposure or current time cut; no energy cut. Same-pixel gaps use the previous raw hit, including pre-cut hits. The nominal model is ToT × 25 ns + 475 ns (Poikela et al., JINST 9 C05013); adjustable, not a measured recovery curve. Busy time is the union of clipped assumed busy intervals. No state crosses acquisitions. Missing exposure means counts only. Loss proxy per pixel/acquisition = observed hits × busy fraction / (1 − busy fraction), assuming stationary independent Poisson would-be pixel triggers and nonparalyzable response. Overlaps beyond tolerance and saturated ToT occurring before the selected interval ends, including pre-cut history, suppress the loss estimate for the affected pixel/acquisition. Coverage is reported. This is not lost photons, not an efficiency correction, and not proof of PNR. Synchrotron bunching, charge sharing, threshold, timestamp error and readout losses are not modeled."
        )
        guide.appendPlainText(
            "Spots and single pixels always use preview time. Only representative photons "
            "use the photon selector. A weak lead or an observed peak need not identify "
            "the truly most illuminated pixel. Do not use these models as corrections."
        )
        self.tabs.addTab(guide, "Guide")
        self.acq.currentIndexChanged.connect(self.invalidate)
        self.layout_choice.currentIndexChanged.connect(self.clear_maps)
        self.photon.currentIndexChanged.connect(self.clear_maps)
        self.population.currentIndexChanged.connect(self.render)
        self.kind.currentIndexChanged.connect(self.draw)
        self.log.toggled.connect(self.draw)
        self.invalidate()

    def set_data(self, data):
        self.data = data
        self.context = None
        self.acq.blockSignals(True)
        self.acq.clear()
        self.acq.addItem("All acquisitions", None)
        if data is not None:
            for i, p in enumerate(data.t3p_files):
                self.acq.addItem(Path(p).name, i)
        self.acq.blockSignals(False)
        self.invalidate()

    def set_pending_rois(self, rois):
        self.rois = rois
        self.invalidate()

    def update_selection(self, context):
        c = (
            None
            if context is None
            else {k: context[k] for k in ("start_s", "end_s", "energy_min_keV", "energy_max_keV")}
        )
        if c != self.context:
            self.context = c
            self.invalidate()

    def set_busy(self, busy):
        self.busy = busy
        if not busy:
            self.stop = None
        for widget in (self.inputs, self.spot, self.pixel, self.comparison):
            widget.setEnabled(not busy)
        self.refresh()

    def refresh(self):
        ready = self.data is not None and self.context is not None
        self.run.setEnabled(ready and not self.busy)
        self.inspect.setEnabled(ready and not self.busy)
        self.save.setEnabled(self.report is not None and not self.busy)
        self.cancel.setEnabled(self.stop is not None and not self.stop.is_set())
        text = "Reconstruct and refresh QC first. Saved reports can be compared separately."
        if ready:
            c = self.context
            text = (
                f"Spots and pixel · [{c['start_s']:g}, {c['end_s']:g}) s · raw hits unfiltered · "
                f"preview photon energy {c['energy_min_keV']:g}–{c['energy_max_keV']:g} keV. "
                + ("Port JSON loaded." if self.rois else "Load port JSON for spots.")
            )
            if any(
                a["timing_warnings"]
                for r in (self.report, self.pixel.report)
                if r
                for a in r["acquisitions"]
            ):
                text += " Timing warnings · see numerical reports."
        self.status.setText(text)

    def clear_maps(self, *_):
        self.report = None
        self.spot.set_report(None)
        self.render()
        self.refresh()

    def clear_pixel(self, *_):
        self.pixel.set_report(None)
        self.refresh()

    def invalidate(self, *_):
        self.clear_maps()
        self.clear_pixel()

    def pick(self, x, y):
        if not self.busy:
            self.coords["x"].setText(str(x))
            self.coords["y"].setText(str(y))
            self.tabs.setCurrentWidget(self.pixel)

    def request_stop(self):
        if self.stop:
            self.stop.set()
            self.cancel.setEnabled(False)
            self.status.setText("Cancelling after the current read, sort or scan block…")

    def calculate(self, checked=False, *, pixel=False):
        if self.busy or not self.context:
            return
        data, rois = self.data, self.rois
        try:
            c = self.context
            cfg = DeadTimeConfig(
                c["start_s"], c["end_s"], **{k: float(w.text()) for k, w in self.fields.items()}
            )
            cfg.edges()
            a = self.acq.currentData()
            ids = None if a is None else (a,)
            segment = float(self.segment.text())
            spots = None
            if pixel:
                x, y = (int(self.coords[k].text()) for k in ("x", "y"))
                text = self.coords["rate"].text().strip()
                supplied = float(text) if text else None
                if x not in range(512) or y not in range(256):
                    raise ValueError("Use x = 0–511 and y = 0–255.")
                self.clear_pixel()
            elif self.layout_choice.currentIndex():
                if not rois:
                    raise ValueError("Load IFM port ROIs JSON before calculating spots.")
                spots = SpotConfig(
                    c["energy_min_keV"],
                    c["energy_max_keV"],
                    self.layout_choice.currentIndex() - 1,
                    int(self.margin.text()),
                    segment,
                    self.photon.currentData(),
                )
                spots.validate()
        except ValueError as exc:
            QMessageBox.warning(self, "Raw diagnostics", str(exc))
            return
        if not pixel:
            self.clear_maps()
        self.stop = stop = Event()

        def work(progress):
            try:
                if pixel:
                    return pixel_report(
                        data, cfg, x, y, segment, supplied, ids, progress, stop.is_set, rois
                    )
                return dead_time_report(data, cfg, rois, ids, progress, spots=spots, cancelled=stop.is_set)
            except InterruptedError:
                return None

        self.runner(work, self.finished, "Reading raw hits…")

    def finished(self, r):
        if r is None or (self.stop and self.stop.is_set()):
            return
        if r.get("schema") == "ifm.pixel_recovery":
            self.pixel.set_report(r)
            self.tabs.setCurrentWidget(self.pixel)
        else:
            self.report = r
            self.render()
            self.spot.set_report(r)
            if r["spots"]:
                self.tabs.setCurrentWidget(self.spot)
        self.refresh()

    def render(self, *_):
        if not self.report:
            self.summary.setPlainText("No results yet.")
            self.draw()
            return
        r = self.report
        p = r["populations"][("full", "time_cut")[self.population.currentIndex()]]

        def fmt(x):
            return "n/a" if x is None else f"{x:,.9g}" if isinstance(x, (int, float)) else str(x)

        def pct(value):
            return fmt(None if value is None else 100 * value)

        lines = [f"{k}: {fmt(v)}" for k, v in p.items() if k not in ("maps", "ports", "gap_histogram")]
        lines += [
            "",
            "Port | Raw hits | Rate (Hz) | Mean busy (%) | Max busy (%) | Lost pixel-hit proxy | Eligible hit fraction",
        ]
        for q in p["ports"]:
            lines.append(
                f"{q['layout']} P{q['port']} | {q['hits']:,} | {fmt(q['raw_hit_rate_hz'])} | {pct(q['mean_busy_fraction'])} | {pct(q['max_pixel_busy_fraction'])} | {fmt(q['estimated_lost_pixel_hits'])} | {fmt(q['model_coverage_fraction'])}"
            )
        lines += ["", "Acquisition audit:"]
        for a in r["acquisitions"]:
            lines.append(
                f"{a['filename']}: {a['raw_records']:,} raw records; {a['outside_configured_exposure']:,} outside exposure; warnings: {a['timing_warnings']}"
            )
        self.summary.setPlainText("\n".join(lines + ["", *r["notes"]]))
        self.draw()

    def draw(self, *_):
        self.plot.select_view(self.kind.currentIndex())
        ax = self.plot.axes(1, 1)[0]
        k = self.kind.currentIndex()
        p = (
            None
            if self.report is None
            else self.report["populations"][("full", "time_cut")[self.population.currentIndex()]]
        )
        xlabel = "Detector x (pixel)"
        ylabel = "Detector y (pixel)"
        if p is None:
            ax.text(
                0.5,
                0.5,
                "Calculate diagnostics to display results.",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.set_axis_off()
        elif k == 0:
            ax.stairs(p["gap_histogram"], self.report["gap_edges_ns"])
            xlabel = "Time since previous hit on same pixel (ns)"
            ylabel = "Count"
            ax.set_yscale("log" if self.log.isChecked() else "linear")
            ax.grid(alpha=0.2)
        else:
            key = (
                "hits",
                "rate_hz",
                "busy_fraction",
                "busy_overlap_hits",
                "estimated_lost_pixel_hits",
                "model_eligible_pixel_seconds",
            )[k - 1]
            val = p["maps"][key]
            if val is None:
                ax.text(
                    0.5,
                    0.5,
                    "Unavailable: no configured exposure.",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                )
            else:
                a = np.asarray(val)
                a = a * 100 if key == "busy_fraction" else a
                if key == "estimated_lost_pixel_hits":
                    a = np.ma.masked_where(np.asarray(p["maps"]["model_eligible_pixel_seconds"]) <= 0, a)
                positive = np.ma.asarray(a).compressed()
                positive = positive[positive > 0]
                norm = (
                    LogNorm(vmin=positive.min(), vmax=max(positive.max(), positive.min() * 1.001))
                    if self.log.isChecked() and positive.size
                    else None
                )
                im = ax.imshow(
                    np.ma.masked_less_equal(a, 0) if norm else a,
                    origin="lower",
                    interpolation="nearest",
                    norm=norm,
                )
                ax.axvline(255.5, color="white", linestyle=":", linewidth=0.8)
                self.plot.fig.colorbar(
                    im, ax=ax, label="%" if key == "busy_fraction" else self.kind.currentText()
                )
        ax.set(title=self.kind.currentText(), xlabel=xlabel, ylabel=ylabel)
        self.plot.done()
