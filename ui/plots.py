"""Matplotlib presentation of already-reconstructed photon quality-control data.

Nothing in this file decodes T3P packets, changes ToA, calibrates ToT, or
clusters pixels. ``analysis.histograms.compute_qc`` supplies the histograms.
The four energy curves can be switched on/off independently without parsing
the detector data again.
"""

from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PyQt6.QtWidgets import QVBoxLayout, QWidget

from analysis.histograms import SENSOR_HEIGHT, SENSOR_WIDTH
from analysis.timing_diagnostics import NEIGHBOR_DT_MAX_NS


def default_plot_styles():
    """Editable titles and labels; their values never affect scientific data."""
    return {
        "image": dict(title="Detector Image", xlabel="x (pixel)",
                      ylabel="y (pixel)", colorbar_label=r"$\log_{10}(\mathrm{counts}+1)$",
                      show_energy_range=True, show_bin_width=False),
        "timeline": dict(title="Selected-Photon Flux",
                         xlabel="Contiguous Active ToA (s)", ylabel="Counts",
                         show_energy_range=True, show_bin_width=True),
        "dt": dict(title="Adjacent-Pixel Time-Walk Distribution",
                   xlabel=r"Neighbor $\Delta t$ (ns)", ylabel="Adjacent Pairs",
                   show_energy_range=False, show_bin_width=True),
        "energy": dict(title="Calibrated Cluster-Energy Spectrum",
                       xlabel="Reconstructed Energy (keV)", ylabel="Counts",
                       show_energy_range=False, show_bin_width=True),
    }


class PlotPanel(QWidget):
    """One independently zoomable/pannable Matplotlib figure in a Qt tab."""

    def __init__(self, kind: str, parent=None):
        super().__init__(parent)
        self.kind = kind
        self.figure = Figure(figsize=(9, 6), constrained_layout=True, dpi=100)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas, stretch=1)
        self.show_placeholder()

    def show_placeholder(self):
        self.figure.clear()
        axis = self.figure.add_subplot(111)
        axis.text(0.5, 0.5, "Select acquisitions and run reconstruction\n"
                  "to display this plot.", ha="center", va="center",
                  fontsize=13, color="#64748b", transform=axis.transAxes)
        axis.set_axis_off()
        self.canvas.draw_idle()

    def render(self, qc: dict, data, context: dict, shown_curves: set[str], style: dict):
        """Render histogram arrays; display selections do not alter ``data``."""
        self.figure.clear()
        axis = self.figure.add_subplot(111)
        if self.kind == "image":
            image = axis.imshow(
                np.log10(qc["hit_map"].T + 1.0),
                origin="lower", extent=[0, SENSOR_WIDTH, 0, SENSOR_HEIGHT],
                cmap="viridis", aspect="equal",
            )
            colorbar = self.figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
            colorbar.set_label(style.get("colorbar_label", ""))

        elif self.kind == "timeline":
            edges = qc["timeline_edges_s"]
            centers = 0.5 * (edges[:-1] + edges[1:])
            axis.plot(centers, qc["timeline_counts"], linewidth=1.25,
                      color="#2563eb", label="Selected flux")
            for boundary_s in data.active_window_starts_s[1:]:
                if context["start_s"] < boundary_s < context["end_s"]:
                    axis.axvline(boundary_s, color="#e74c3c", linestyle="--",
                                 linewidth=0.9, alpha=0.7)
            axis.set_xlim(context["start_s"], context["end_s"])

        elif self.kind == "dt":
            edges = qc["neighbor_dt_edges_ns"]
            centers = 0.5 * (edges[:-1] + edges[1:])
            axis.step(centers, qc["neighbor_dt_counts"], where="mid",
                      linewidth=1.35, color="#2563eb", label="Adjacent hits")
            axis.axvline(data.charge_window_ns, color="#e74c3c", linewidth=1.5,
                         label=f"Active window ({data.charge_window_ns:g} ns)")
            axis.axvline(data.recommended_charge_window_ns,
                         color="#16a34a", linestyle="--", linewidth=1.5,
                         label=f"99.5% knee ({data.recommended_charge_window_ns:g} ns)")
            if np.any(qc["neighbor_dt_counts"] > 0):
                axis.set_yscale("log")
            axis.set_xlim(0.0, NEIGHBOR_DT_MAX_NS)
            axis.legend(loc="upper right", fontsize=9)

        elif self.kind == "energy":
            edges = qc["energy_edges_keV"]
            centers = 0.5 * (edges[:-1] + edges[1:])
            definitions = (
                ("total", "energy_counts", "peak_total_keV", "Total", "#1f618d", "-", 1.5),
                ("singlet", "energy_counts_singlet", "peak_singlet_keV", "1-px singlets", "#27ae60", "--", 1.1),
                ("doublet", "energy_counts_doublet", "peak_doublet_keV", "2-px doublets", "#d35400", ":", 1.1),
                ("multiplet", "energy_counts_multiplet", "peak_multiplet_keV", "3+ px multiplets", "#8e44ad", "-.", 1.0),
            )
            for name, counts_key, peak_key, label, color, linestyle, width in definitions:
                if name not in shown_curves:
                    continue
                peak = qc[peak_key]
                suffix = f" (peak {peak:.1f} keV)" if peak is not None and name != "multiplet" else ""
                axis.step(centers, qc[counts_key], where="mid", linewidth=width,
                          linestyle=linestyle, color=color, label=label + suffix)
            axis.set_xlim(context["energy_min_keV"], context["energy_max_keV"])
            if shown_curves:
                axis.legend(loc="upper right", fontsize=9)
            else:
                axis.text(0.5, 0.5, "Select a spectrum curve above",
                          ha="center", va="center", transform=axis.transAxes)
        else:
            raise ValueError(f"Unknown plot kind: {self.kind}")

        if self.kind != "image":
            axis.grid(True, alpha=0.25)
        title = style["title"]
        if title.strip() and style.get("show_energy_range"):
            title += (f" ({context['energy_min_keV']:g}–"
                      f"{context['energy_max_keV']:g} keV)")
        ylabel = style["ylabel"]
        if ylabel.strip() and style.get("show_bin_width"):
            width = {"timeline": ("timeline_bin_s", "s"),
                     "dt": ("dt_bin_width_ns", "ns"),
                     "energy": ("energy_bin_width_keV", "keV")}.get(self.kind)
            if width:
                ylabel += f" / {context[width[0]]:g} {width[1]}"
        axis.set_title(title, fontweight="bold")
        axis.set_xlabel(style["xlabel"])
        axis.set_ylabel(ylabel)
        self.canvas.draw_idle()
