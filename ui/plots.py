"""Matplotlib presentation of already-reconstructed photon quality-control data.

Nothing in this file decodes T3P packets, changes ToA, calibrates ToT, or
clusters pixels. ``analysis.histograms.compute_qc`` supplies the histograms.
Exact cluster-size energy curves can be switched on/off independently without parsing
the detector data again.
"""

from __future__ import annotations

import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle
from ui.plot_widget import PlotWidget
from analysis.histograms import SENSOR_HEIGHT, SENSOR_WIDTH
from ui.energy_spectrum import draw_exact_energy
from analysis.timing_diagnostics import NEIGHBOR_DT_MAX_NS

IMAGE_SCALE_LOG1P = "Log10(counts + 1)"
IMAGE_SCALE_LOG = "Log"
IMAGE_SCALE_LINEAR = "Linear"
IMAGE_SCALES = (IMAGE_SCALE_LOG1P, IMAGE_SCALE_LOG, IMAGE_SCALE_LINEAR)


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


class PlotPanel(PlotWidget):
    """One independently zoomable/pannable Matplotlib figure in a Qt tab."""

    def __init__(self, kind: str, parent=None):
        defaults = default_plot_styles()[kind]
        options = {"show_energy_range": ("Append energy range to the default title",
                                        defaults["show_energy_range"])}
        if kind != "image":
            options["show_bin_width"] = ("Append bin width to the default count label",
                                         defaults["show_bin_width"])
        colorbar_scales = IMAGE_SCALES if kind == "image" else None
        super().__init__((9, 6), parent=parent, label_options=options,
                         colorbar_scales=colorbar_scales)
        self.figure = self.fig
        self.kind = kind
        self.show_placeholder()

    def show_placeholder(self):
        axis = self.axes(1, 1)[0]
        axis.text(0.5, 0.5, "Select acquisitions and run reconstruction\n"
                  "to display this plot.", ha="center", va="center",
                  fontsize=13, color="#64748b", transform=axis.transAxes)
        axis.set_axis_off()
        self.done()

    def render(self, qc: dict, data, context: dict, shown_curves: set[str], style: dict,
               log_energy_counts: bool = False, *, raw_label=None, roi_boxes=()):
        """Render histogram arrays; display selections do not alter ``data``."""
        axis = self.axes(1, 1)[0]
        if self.kind == "image":
            counts = np.asarray(qc["hit_map"], dtype=float).T
            scale = self.settings.get("color_scale", IMAGE_SCALE_LOG1P)
            if scale == IMAGE_SCALE_LOG1P:
                image = axis.imshow(
                    np.log10(counts + 1.0),
                    origin="lower", extent=[0, SENSOR_WIDTH, 0, SENSOR_HEIGHT],
                    cmap="viridis", aspect="equal",
                )
                colorbar_label = style.get("colorbar_label", r"$\log_{10}(\mathrm{counts}+1)$")
            elif scale == IMAGE_SCALE_LOG:
                positive = counts[counts > 0]
                if positive.size:
                    vmin = float(positive.min())
                    vmax = float(positive.max())
                    if vmax <= vmin:
                        vmax = vmin * 10.0
                    norm = LogNorm(vmin=vmin, vmax=vmax)
                else:
                    norm = LogNorm(vmin=1.0, vmax=10.0)
                image = axis.imshow(
                    np.ma.masked_less_equal(counts, 0),
                    origin="lower", extent=[0, SENSOR_WIDTH, 0, SENSOR_HEIGHT],
                    cmap="viridis", aspect="equal", norm=norm,
                )
                if not positive.size:
                    axis.text(
                        0.5, 0.5, "No positive values for log scale" if raw_label else "No positive counts for log scale",
                        ha="center", va="center", fontsize=12, color="#64748b",
                        transform=axis.transAxes,
                    )
                colorbar_label = "Counts"
            elif scale == IMAGE_SCALE_LINEAR:
                image = axis.imshow(
                    counts,
                    origin="lower", extent=[0, SENSOR_WIDTH, 0, SENSOR_HEIGHT],
                    cmap="viridis", aspect="equal",
                )
                colorbar_label = "Counts"
            else:
                raise ValueError(f"Unknown detector image scale: {scale}")
            colorbar = self.fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
            colorbar.set_label(raw_label or colorbar_label)
            # Main image coordinates are pixel edges (other ROI maps center on integers).
            for port, bounds in enumerate(roi_boxes, 1):
                if bounds is None:
                    continue
                x0, x1, y0, y1 = bounds
                color = f"C{port-1}"
                axis.add_patch(Rectangle((x0, y0), x1-x0, y1-y0, fill=False, edgecolor=color, lw=2))
                axis.annotate(f"P{port}", ((x0+x1)/2, y1), xytext=(0, 5),
                              textcoords="offset points", ha="center", color=color, fontsize=9)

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
                         gid="active-window", label=f"Active window ({data.charge_window_ns:g} ns)")
            axis.axvline(data.recommended_charge_window_ns,
                         color="#16a34a", linestyle="--", linewidth=1.5,
                         gid="recommended-window", label=f"99.5% knee ({data.recommended_charge_window_ns:g} ns)")
            if np.any(qc["neighbor_dt_counts"] > 0):
                axis.set_yscale("log")
            axis.set_xlim(0.0, NEIGHBOR_DT_MAX_NS)
            axis.legend(loc="upper right", fontsize=9)

        elif self.kind == "energy":
            draw_exact_energy(axis, qc, context, shown_curves, log_energy_counts)
        else:
            raise ValueError(f"Unknown plot kind: {self.kind}")

        if self.kind != "image":
            axis.grid(True, alpha=0.25)
        title = style["title"]
        if not raw_label and title.strip() and self.settings["show_energy_range"]:
            title += (f" ({context['energy_min_keV']:g}–"
                      f"{context['energy_max_keV']:g} keV)")
        ylabel = style["ylabel"]
        if ylabel.strip() and self.settings.get("show_bin_width"):
            width = {"timeline": ("timeline_bin_s", "s"),
                     "dt": ("dt_bin_width_ns", "ns"),
                     "energy": ("energy_bin_width_keV", "keV")}.get(self.kind)
            if width:
                ylabel += f" / {context[width[0]]:g} {width[1]}"
        axis.set_title(title, fontweight="bold")
        axis.set_xlabel(style["xlabel"])
        axis.set_ylabel(ylabel)
        self.done()
