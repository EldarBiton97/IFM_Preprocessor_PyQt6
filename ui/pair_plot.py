"""Plot aggregated delays only. All display changes reuse the same counters."""
import numpy as np

MODES = ("Pair counts", "Unit-area density (1/ns)", "Observed / Poisson")


def draw_pairs(ax, report, visible, mode, overlay, log_x, log_y, markers):
    edges = report["edges_ns"]
    centers = (edges[1:] + edges[:-1]) / 2
    raw = report["settings"]["population"] == "raw"
    cross = report["settings"].get("cross")
    def histogram(values, marker="", **style):
        if cross:
            # Preserve short end bins and the true edge of the zero-delay bin.
            ax.step(edges, np.r_[values, values[-1]], where="post", **style)
        else:
            ax.step(centers, values, where="mid", marker=marker, **style)

    positive = False
    for i, series in enumerate(report["series"]):
        name = series["name"]
        if name not in visible or series["measured"] is None:
            continue
        values = series[("measured", "density_per_ns", "observed_over_expected")[mode]]
        # Positive centers retain the entire first bin even when the plot
        # editor overrides an initially linear time axis with a log scale.
        color = f"C{i % 10}"
        if values is not None:
            y = np.asarray(values, dtype=float)
            positive |= bool(np.any(y > 0))
            label = f"{name}  (Δt=0: {series['zero_delay_pairs']:,})"
            histogram(y, label=label, color=color, gid="pairs-" + name,
                    linewidth=1.2, marker="." if len(y) == 1 or mode == 2 else "")
        if overlay and mode != 2 and series["expected"] is not None:
            ref = series["expected"]
            if mode == 1:
                if not ref.sum():
                    continue
                ref = ref / ref.sum() / np.diff(edges)
            positive |= bool(np.any(ref > 0))
            histogram(ref, color=color, linestyle="--",
                    marker="." if len(ref) == 1 else "", gid="poisson-" + name,
                    label="Poisson · " + name, linewidth=1.)
    if mode == 2:
        ax.axhline(1, color="0.4", linestyle=":", label="Independent reference", gid="unity")
    for key, value, color, style in markers:
        ax.axvline(value, color=color, linestyle=style, linewidth=1.4, gid=key,
                   label=f"{key} ({value:g} ns)")
    if log_x and cross:
        ax.set_xscale("symlog", linthresh=report["settings"]["bin_ns"])
    elif log_x:
        ax.set_xscale("log")
    if log_y and positive:
        ax.set_yscale("log")
    if not positive:
        ax.text(.5, .55, "No positive values in visible curves", ha="center",
                transform=ax.transAxes)
    ax.set_xlim(edges[0] if cross else (centers[0] / 2 if log_x else 0), edges[-1])
    ax.grid(True, alpha=.22)
    title = ("Raw adjacent-pixel delays · " + report["boundary"].split(" endpoints")[0]
             + " inside" if raw else "Reconstructed photon pairs · " + report["regions"][0]["name"])
    cfg = report["settings"]
    if cross:
        title = report["classification"]
    if cfg["population"] == "selected":
        title += f" · {cfg['energy_min_keV']:g}–{cfg['energy_max_keV']:g} keV"
    elif not raw:
        title += " · " + ("all clusters" if cfg["population"] == "all" else "valid energy")
    ax.set(title=title, xlabel="Pair delay (ns, bin centers including first bin)", ylabel=MODES[mode])
    if cross:
        ax.set_xlabel("Signed delay τ (ns)")
        if mode == 2:
            ax.set_ylabel("g² · observed / expected")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="upper right")


def draw_output_ratio(ax, report):
    if report is None or report["output_ratio"] is None:
        ax.text(.5, .5, "Calculate signed pairs with P2, P5, P3 and P6 defined.",
                transform=ax.transAxes, ha="center")
        ax.set_axis_off()
        return
    for a in report["acquisitions"]:
        rows = [q for q in a.get("output_bins", []) if q["D"] is not None]
        if rows:
            ax.errorbar([(q["start_s"] + q["end_s"])/2 for q in rows],
                        [q["D"] for q in rows], [q["counting_sigma"] or 0. for q in rows],
                        fmt=".", label=a["filename"])
    if ax.get_legend_handles_labels()[0]:
        ax.legend()
    else:
        ax.text(.5, .5, "No defined D bins", transform=ax.transAxes, ha="center")
    ax.set(title="Output consistency · approximate counting errors for positive D",
           xlabel="Aligned time (s)", ylabel="D = (N2/N5)/(N3/N6)")


def output_rows(report):
    yield "filename", "start_s", "end_s", "P2", "P5", "P3", "P6", "D", "counting_sigma"
    for a in report["acquisitions"]:
        for q in a.get("output_bins", []):
            yield (a["filename"], *(q[k] for k in ("start_s", "end_s", "P2", "P5", "P3", "P6",
                                                  "D", "counting_sigma")))
