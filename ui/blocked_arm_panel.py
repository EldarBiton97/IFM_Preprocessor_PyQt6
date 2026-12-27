"""A standalone prediction, deliberately independent of detector counts."""

from PyQt6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from analysis.counting_models import blocked_arm
from ui.diagnostic_controls import export_table, fields, number, summary_box
from ui.plot_widget import PlotWidget


def probability_rows(r):
    yield "sweep", "duration_ns", "flux_hz", "p_none", "p_additional"
    for key in ("duration_ns", "flux_hz"):
        row = r["by_" + key.split("_")[0]]
        for j, x in enumerate(row[key]):
            yield (
                key,
                x if key == "duration_ns" else row["duration_ns"],
                x if key == "flux_hz" else row["flux_hz"],
                row["p_none"][j],
                row["p_additional"][j],
            )


class BlockedArmPanel(QWidget):
    def __init__(self, runner):
        super().__init__()
        self.runner = runner
        self.report = None
        v = QVBoxLayout(self)
        label = QLabel(
            "Model only · Independent homogeneous Poisson arrivals given a dark-port detection. "
            "Enter an external blocked-arm flux. Bunch structure and correlated losses are omitted."
        )
        label.setWordWrap(True)
        v.addWidget(label)
        row = QHBoxLayout()
        v.addLayout(row)
        form = QFormLayout()
        row.addLayout(form)
        self.inputs = fields(
            form,
            (
                ("flux", "Blocked-arm flux (photons/s)", ""),
                ("lower", "Optional lower flux", ""),
                ("upper", "Optional upper flux", ""),
                ("duration", "Full interval (ns)", "20"),
                ("targets", "Required P(none) (%)", "99, 99.9, 99.99"),
            ),
            self.clear,
        )
        self.summary = summary_box()
        row.addWidget(self.summary, 1)
        bar = QHBoxLayout()
        v.addLayout(bar)
        self.run = QPushButton("Predict")
        self.run.clicked.connect(self.calculate)
        self.kind = QComboBox()
        self.kind.addItems(("Vary duration", "Vary flux"))
        self.kind.currentIndexChanged.connect(self.draw)
        self.save = QPushButton("Save model JSON / CSV…")
        self.save.clicked.connect(
            lambda: export_table(self, runner, "blocked_arm", self.report, probability_rows)
        )
        for w in (self.run, self.kind, self.save):
            bar.addWidget(w)
        self.plot = PlotWidget(redraw=self.draw)
        v.addWidget(self.plot, 1)
        self.clear()

    def clear(self):
        self.report = None
        self.save.setEnabled(False)
        self.summary.clear()
        self.draw()

    def calculate(self):
        vals = {k: w.text().strip() for k, w in self.inputs.items()}
        try:
            self.report = blocked_arm(
                float(vals["flux"]),
                float(vals["duration"]),
                float(vals["lower"]) if vals["lower"] else None,
                float(vals["upper"]) if vals["upper"] else None,
                list(map(float, vals["targets"].split(","))),
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Blocked arm", str(exc))
            return
        lines = ["Flux (Hz) | P(no additional) | P(≥1 additional)"]
        for k, q in self.report["points"].items():
            lines.append(f"{k} {q['flux_hz']:g} | {number(q['p_none'])} | {number(q['p_additional'])}")
        lines.append("Maximum compatible flux (photons/s)")
        for q in self.report["limits"]:
            lines.append(f"{q['required_none_percent']:g}%   {number(q['maximum_hz'])}")
        self.summary.setPlainText("\n".join(lines))
        self.save.setEnabled(True)
        self.draw()

    def draw(self):
        k = self.kind.currentIndex()
        self.plot.select_view(k)
        ax = self.plot.axes(1, 1)[0]
        if self.report:
            row = self.report[("by_duration", "by_flux")[k]]
            x = row[("duration_ns", "flux_hz")[k]]
            ax.plot(x, row["p_none"], label="No additional photon")
            ax.plot(x, row["p_additional"], label="At least one additional photon")
            fixed = f"{row['duration_ns']:g} ns" if k else f"{row['flux_hz']:g} photons/s"
            ax.set(
                xlabel=("Full duration (ns)", "Blocked-arm flux (photons/s)")[k],
                ylabel="Conditional probability",
                title="Poisson prediction · " + fixed,
            )
            ax.legend()
        else:
            ax.set_axis_off()
        self.plot.done()
