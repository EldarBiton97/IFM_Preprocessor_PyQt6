"""Cached spot, single-channel and report comparison views."""

from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from analysis.spot_stability import compare_spots, load_comparison
from data_export.loading_export import pixel_rows, spot_rows
from ui.diagnostic_controls import export_table, number, summary_box
from ui.loading_plots import PIXEL_VIEWS, SPOT_VIEWS, draw_pixel, draw_spot
from ui.plot_widget import PlotWidget


def _winner(p):
    return f"({p['x']}, {p['y']}) · chip {p['chip']} · local {p['chip_local_index']}" if p else "no hits"


def _spot_text(region):
    lines = [
        f"{k} = {number(region[k])}"
        for k in (
            "hits",
            "raw_hz",
            "photons",
            "photon_hz",
            "mean_hz",
            "median_hz",
            "maximum_hz",
            "coverage",
        )
    ]
    i = region["hottest_index"]
    if i is not None:
        lines.append(f"Peak {_winner(region['pixels'][i])} · uncertain lead = {region['uncertain']}")
    lines.append(
        "x,y | chip:local | hits | Hz | fraction | photon Hz | busy | eligible hit fraction | wins"
    )
    reasons = []
    for p in region["pixels"]:
        lines.append(
            f"{p['x']},{p['y']} | {p['chip']}:{p['chip_local_index']} | "
            + " | ".join(
                number(p[k])
                for k in (
                    "hits",
                    "raw_hz",
                    "fraction",
                    "photon_hz",
                    "busy_fraction",
                    "coverage",
                    "hottest_segments",
                )
            )
        )
        for a in p["audit"]:
            if not a["eligible"]:
                reasons.append(
                    f"{p['x']},{p['y']} file {a['acquisition_index']} · {a['hits']} hits excluded · "
                    f"saturated {a['saturated_history']} ({a['saturated_in_cut']} in cut) · "
                    f"overlaps {a['overlap_history']} ({a['overlaps_in_cut']} in cut) · "
                    f"busy {a['busy_s']:.6g}/{a['exposure_s']:.6g} s"
                )
    lines.append("Excluded hit counts by history (pre-cut-only is a subset)")
    lines.extend(f"{k} = {v:,}" for k, v in region["excluded_hits"].items())
    lines.extend(
        [
            "",
            "Excluded pixel/acquisition histories (including pre-cut flags)",
            *reasons,
            "",
            "File | start–end (s) | peak x,y | uncertain | peak Hz | global pixel Hz | centroid",
        ]
    )
    for q in region["segments"]:
        lines.append(
            f"{q['acquisition_index']} | {q['start_s']:.8g}–{q['end_s']:.8g} | "
            f"{q['hottest_xy']} | {q['uncertain']} | {number(q['hottest_hz'])} | "
            f"{number(q['global_hz'])} | {q['centroid_xy']}"
        )
    return lines


def _pixel_text(r):
    lines = [_winner(r["pixel"])]
    for key in (
        "hits",
        "exposure_s",
        "raw_hz",
        "tot_mean_ns",
        "tot_median_ns",
        "recovery_mean_ns",
        "recovery_median_ns",
        "busy_fraction",
        "short_gaps",
        "overlaps",
        "saturated",
        "invalid_history",
        "eligible_hits",
        "eligible_seconds",
        "hit_coverage",
        "exposure_coverage",
        "gap_overflow",
    ):
        lines.append(f"{key} = {number(r[key])}")
    lines.append("Gap statistics (ns, including display overflow)")
    lines += [f"{k} = {number(v)}" for k, v in r["gap_stats"].items()]
    lines.append("Predicted probability of another trigger")
    lines += [f"{k} = {number(v)}" for k, v in r["probabilities"].items()]
    for a in r["acquisitions"]:
        lines.extend(["", a["filename"], *a["timing_warnings"]])
        if "omitted" in a:
            lines.append(a["omitted"])
            continue
        lines.append(
            f"{a['hits']} hits · busy fraction {number(a['busy_fraction'])} · eligible {a['eligible']}"
        )
        lines.append(f"History · {a['saturated_history']} saturated · {a['overlap_history']} overlap flags")
        for k, v in a["rates_hz"].items():
            lines.append(f"{k} · {number(v)} Hz · P = {number(a['probabilities'][k])}")
    return "\n".join(lines + ["", *r["notes"]])


def connect_map(plot, active, pick):
    def clicked(event):
        if (
            event.button == 1
            and event.inaxes in plot.data_axes
            and active()
            and not plot.toolbar.mode
            and event.xdata is not None
            and event.ydata is not None
        ):
            x, y = round(event.xdata), round(event.ydata)
            if x in range(512) and y in range(256):
                pick(x, y)

    plot.canvas.mpl_connect("button_press_event", clicked)


class LoadingView(QWidget):
    def __init__(self, runner, pick, pixel=False):
        super().__init__()
        self.pixel, self.runner, self.report = pixel, runner, None
        v = QVBoxLayout(self)
        row = QHBoxLayout()
        v.addLayout(row)
        self.region = QComboBox()
        self.kind = QComboBox()
        self.kind.addItems(PIXEL_VIEWS if pixel else SPOT_VIEWS)
        self.log_x, self.log_y = QCheckBox("Log gap"), QCheckBox("Log y / density")
        self.peak = QPushButton("Use peak pixel")
        self.peak.clicked.connect(lambda: pick(self.winner()["x"], self.winner()["y"]))
        for w in (self.kind, self.log_x, self.log_y) if pixel else (self.region, self.kind, self.peak):
            row.addWidget(w)
        self.save = QPushButton("Save JSON / CSV…")
        self.save.clicked.connect(self.export)
        row.addWidget(self.save)
        self.status = QLabel()
        self.status.setWordWrap(True)
        v.addWidget(self.status)
        tabs = QTabWidget()
        self.plot = PlotWidget(redraw=self.draw)
        self.summary = summary_box()
        tabs.addTab(self.plot, "Plots")
        tabs.addTab(self.summary, "Numbers and coverage")
        v.addWidget(tabs, 1)
        if not pixel:
            connect_map(self.plot, lambda: self.report and self.kind.currentIndex() <= 2, pick)
        self.kind.currentIndexChanged.connect(self.draw)
        self.log_x.toggled.connect(self.draw)
        self.log_y.toggled.connect(self.draw)
        self.region.currentIndexChanged.connect(self.refresh)
        self.set_report(None)

    def set_report(self, r):
        self.report = r
        if not self.pixel:
            self.region.blockSignals(True)
            self.region.clear()
            if r and r.get("spots"):
                self.region.addItems(list(r["spots"]["regions"]))
            self.region.blockSignals(False)
        self.refresh()

    def selected(self):
        return self.report["spots"]["regions"][self.region.currentText()] if self.region.count() else None

    def winner(self):
        region = self.selected()
        if region and region["hottest_index"] is not None:
            return region["pixels"][region["hottest_index"]]

    def refresh(self):
        r = self.report
        self.save.setEnabled(bool(r and (self.pixel or self.region.count())))
        self.peak.setEnabled(bool(self.winner()))
        self.summary.clear()
        if self.pixel:
            self.status.setText(
                "Choose coordinates or click a raw map, then inspect."
                if not r
                else f"{_winner(r['pixel'])} · {r['hits']:,} hits · busy {number(r['busy_fraction'])} · "
                f"eligible hit fraction {number(r['hit_coverage'])} · predictions only"
            )
            if r:
                self.summary.setPlainText(_pixel_text(r))
        elif self.region.count():
            s = r["spots"]
            self.status.setText(f"{s['layout']} · {_winner(self.winner())} · {s['caution']}")
            self.summary.setPlainText(
                "\n".join([s["selection"], s["photon_population"], *_spot_text(self.selected())])
            )
        else:
            self.status.setText(
                ((r or {}).get("spots") or {}).get(
                    "unavailable", "Load ROIs, select a spot layout and calculate raw hit diagnostics."
                )
            )
        self.draw()

    def draw(self):
        k = self.kind.currentIndex()
        self.plot.select_view(k)
        ax = self.plot.axes(2 if not self.pixel and k in (3, 6) else 1, 1)[0]
        self.log_x.setEnabled(k == 1)
        self.log_y.setEnabled(k not in (8, 9))
        if self.pixel and self.report:
            p = self.report["pixel"]
            ax.set_title(f"({p['x']}, {p['y']}) · {self.kind.currentText()}")
            draw_pixel(self.plot, ax, self.report, k, self.log_x.isChecked(), self.log_y.isChecked())
        elif self.region.count():
            ax.set_title(f"{self.region.currentText()} · {self.kind.currentText()}")
            draw_spot(self.plot, ax, self.selected(), k, self.report["settings"]["tot_tick_ns"])
        else:
            for a in self.plot.data_axes:
                a.set_axis_off()
        self.plot.done()

    def export(self):
        k = self.kind.currentIndex()
        if self.pixel:
            export_table(self, self.runner, "pixel_recovery", self.report, lambda r: pixel_rows(r, k))
        else:
            name = self.region.currentText()
            export_table(
                self,
                self.runner,
                "dead_time_diagnostics",
                self.report,
                lambda r: spot_rows(r["spots"]["regions"][name], k),
            )


class ComparisonView(QWidget):
    def __init__(self, runner, pick):
        super().__init__()
        self.runner, self.pick, self.reports = runner, pick, [None, None]
        v = QVBoxLayout(self)
        row = QHBoxLayout()
        v.addLayout(row)
        self.region = QComboBox()
        self.use = []
        for i, label in enumerate("AB"):
            load = QPushButton(f"Load {label} JSON…")
            load.clicked.connect(lambda _, j=i: self.load(j))
            row.addWidget(load)
            button = QPushButton(f"Use {label} peak")
            button.clicked.connect(lambda _, j=i: self.choose(j))
            row.addWidget(button)
            self.use.append(button)
        row.addWidget(self.region)
        self.save = QPushButton("Save comparison…")
        self.save.clicked.connect(lambda: export_table(self, runner, "spot_comparison", self.result))
        row.addWidget(self.save)
        self.summary = summary_box()
        v.addWidget(self.summary)
        self.plot = PlotWidget(redraw=self.draw)
        v.addWidget(self.plot, 2)
        self.region.currentIndexChanged.connect(self.refresh)
        self.refresh()

    def load(self, j):
        path, _ = QFileDialog.getOpenFileName(self, "Load Dead Time report", "", "JSON (*.json)")
        if path:
            self.runner(
                lambda _: load_comparison(path), lambda r: self.loaded(j, r), "Reading spot report…"
            )

    def loaded(self, j, r):
        self.reports[j] = r
        names = [list(a["regions"]) for a in self.reports if a]
        self.region.blockSignals(True)
        self.region.clear()
        self.region.addItems([name for name in names[0] if all(name in n for n in names)])
        self.region.blockSignals(False)
        self.refresh()

    def choose(self, j):
        p = self.reports[j]["regions"][self.region.currentText()]["hottest"]
        self.pick(p["x"], p["y"])

    def refresh(self):
        name = self.region.currentText()
        self.result = compare_spots(*self.reports, name) if name and all(self.reports) else None
        self.save.setEnabled(bool(self.result))
        lines = [
            "Load two Dead Time JSONs with spot statistics. Check cuts, settings and physical layouts."
        ]
        for j, a in enumerate(self.reports):
            self.use[j].setEnabled(bool(name and a and a["regions"][name]["hottest"]))
            if a:
                lines.append(f"{'AB'[j]} · {a['layout']} · {a['source']} · {a['exposure_s']:g} s")
                lines.extend(a["timing_warnings"])
        if self.result:
            same = self.result["same_pixel"]
            lines.append(f"Same observed peak pixel = {same if same is not None else 'unavailable'}")
            for label, a in zip("AB", self.result["measurements"]):
                q = a["region"]
                lines.append(
                    f"{label} · {_winner(q['hottest'])} · uncertain {q['uncertain']} · bounds {q['bounds']}"
                )
                lines.append(f"Raw {q['raw_hz']:.8g} Hz · representative {q['photon_hz']:.8g} Hz")
                lines.append(f"{a['settings']} · {a['spot_settings']}")
                for p in a["pixels"]:
                    lines.append(
                        f"({p['x']}, {p['y']}) · {p['rate_hz']:.7g} Hz · busy {p['busy_fraction']:.7g}"
                        f" · eligible {p['model_eligible_hits']}/{p['hits']}"
                    )
        elif all(self.reports):
            lines.append("No shared port name. Check layout and padding.")
        self.summary.setPlainText("\n".join(lines))
        self.draw()

    def draw(self):
        ax = self.plot.axes(1, 1)[0]
        if self.result and self.result["measurements"][0]["pixels"]:
            for j, a in enumerate(self.result["measurements"]):
                ax.bar(
                    [i + (j - 0.5) * 0.35 for i in range(len(a["pixels"]))],
                    [p["rate_hz"] for p in a["pixels"]],
                    width=0.35,
                    label="AB"[j],
                )
            ax.set_xticks(range(len(a["pixels"])), [f"({p['x']}, {p['y']})" for p in a["pixels"]])
            ax.set(xlabel="Same physical coordinates in both files", ylabel="Recorded raw rate (Hz)")
            ax.legend()
        else:
            ax.set_axis_off()
        self.plot.done()
