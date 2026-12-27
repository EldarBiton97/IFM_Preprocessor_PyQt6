"""Views of cached segment counts. No detector processing in the GUI thread."""

import numpy as np
from matplotlib.colors import LogNorm

SPOT_VIEWS = (
    "Raw hit rate map",
    "Representative photon rate map",
    "Hottest segment frequency",
    "Hottest coordinates",
    "Hottest and global peak rate",
    "Pixel hit fractions",
    "Raw centroid",
    "Raw and representative rates",
    "ToT by ROI raw rate",
    "Cluster size by ROI raw rate",
    "Energy by ROI raw rate",
)
PIXEL_VIEWS = (
    "Raw hits by segment",
    "Inter-hit gaps",
    "ToT pulse",
    "Nominal recovery",
    "Available time after recovery",
    "Recovery vs subsequent gap",
    "Busy fraction",
    "Gap percentiles",
    "ToT by pixel raw rate",
    "Additional trigger prediction",
)


def _series(ax, rows, curves, ylabel):
    t = [(q["start_s"] + q["end_s"]) / 2 for q in rows]
    for name, values in curves:
        ax.plot(t, values, ".", label=name)
    ax.set(xlabel="Aligned segment midpoint (s)", ylabel=ylabel)
    if len(curves) > 1:
        ax.legend()


def _heat(plot, ax, group, values, ylabel):
    total = values.sum(axis=1, keepdims=True)
    fractions = np.divide(values, total, out=np.full(values.shape, np.nan), where=total > 0)
    image = ax.pcolormesh(
        group["rate_edges_hz"], np.arange(values.shape[1] + 1), fractions.T, shading="flat"
    )
    plot.fig.colorbar(image, ax=ax, label="Fraction within rate bin")
    ax.set(xlabel="Observed raw hit rate (Hz)", ylabel=ylabel)


def draw_spot(plot, ax, region, k, tick):
    rows, pixels = region["segments"], region["pixels"]
    if k <= 2:
        x, u, y, v = region["bounds"]
        key = ("raw_hz", "photon_hz", "hottest_segments")[k]
        image = np.array([p[key] for p in pixels]).reshape(v - y, u - x)
        im = ax.imshow(
            image, origin="lower", interpolation="nearest", extent=(x - 0.5, u - 0.5, y - 0.5, v - 0.5)
        )
        plot.fig.colorbar(im, ax=ax, label="Segments" if k == 2 else "Hz")
        ax.set(xlabel="Detector x", ylabel="Detector y")
    elif k in (3, 6):
        key = "hottest_xy" if k == 3 else "centroid_xy"
        axes = plot.data_axes
        for i, a in enumerate(axes):
            values = [q[key][i] if q[key] is not None else None for q in rows]
            _series(a, rows, [("Position", values)], "xy"[i] + " (pixels)")
            if k == 3:
                weak = [j for j, q in enumerate(rows) if q["uncertain"] and values[j] is not None]
                if weak:
                    a.plot(
                        [(rows[j]["start_s"] + rows[j]["end_s"]) / 2 for j in weak],
                        [values[j] for j in weak],
                        "rx",
                        label="Uncertain lead",
                    )
                    a.legend()
    elif k in (4, 7):
        curves = (
            (("Segment peak", "hottest_hz"), ("Global peak pixel", "global_hz"))
            if k == 4
            else (("Physical hits", "raw_hz"), ("Representative photons", "photon_hz"))
        )
        _series(ax, rows, [(label, [q[key] for q in rows]) for label, key in curves], "Recorded rate (Hz)")
    elif k == 5:
        values = np.asarray(
            [q["fractions"] if q["fractions"] is not None else np.full(len(pixels), np.nan) for q in rows]
        )
        im = ax.imshow(values.T, origin="lower", aspect="auto", interpolation="nearest")
        if len(pixels) <= 32:
            ax.set_yticks(range(len(pixels)), [f"{p['x']},{p['y']}" for p in pixels])
        ax.set(
            xlabel="Chronological segment index",
            ylabel="Pixel (x,y)" if len(pixels) <= 32 else "Pixel index",
        )
        plot.fig.colorbar(im, ax=ax, label="Share of raw hits")
    else:
        group = region["rate_spectra"]
        if k == 8:
            _heat(plot, ax, group, group["tot_groups_of_16_ticks"], f"ToT group ({16 * tick:g} ns each)")
        elif k == 9:
            _heat(plot, ax, group, group["cluster_size_1_to_10plus"], "Cluster pixels")
            ax.set_yticks(np.arange(10) + 0.5, [*map(str, range(1, 10)), "10+"])
        else:
            _heat(plot, ax, group, group["valid_energy_underflow_1keV_overflow"], "Usable energy (keV)")
            ax.set_yticks([0.5, 11, 21, 31, 41, 51, 61.5], ["<0", "10", "20", "30", "40", "50", "≥60"])


def draw_pixel(plot, ax, r, k, log_x, log_y):
    rows = r["segments"]
    if k in (0, 6, 7):
        keys, label = {
            0: (["hits"], "Raw hits"),
            6: (["busy_fraction"], "Modeled busy fraction"),
            7: (["p5", "p50", "p95"], "Same-pixel gap (ns)"),
        }[k]
        _series(ax, rows, [(key, [q[key] for q in rows]) for key in keys], label)
    elif k == 1:
        edges = r["gap_edges_ns"]
        ax.step((edges[1:] + edges[:-1]) / 2, r["gap_counts"], where="mid")
        ax.set(xlabel="Same-pixel gap (ns, bin center)", ylabel="Gaps")
        if log_x:
            ax.set_xscale("log")
    elif k in (2, 3):
        x = r["tot_ns" if k == 2 else "recovery_ns"]
        ax.step(x, r["pulse_counts"], where="mid")
        ax.set(xlabel=PIXEL_VIEWS[k] + " (ns)", ylabel="Recorded hits")
    elif k == 4:
        edges = r["wait_edges_ns"]
        ax.stairs(r["wait_counts"], edges, label="Recorded gaps − preceding recovery")
        for name, values in r["exponential_counts"].items():
            ax.stairs(values, edges, label=name, linestyle="--")
        ax.set(xlabel="Modeled available time (ns)", ylabel="Count per variable-width bin")
        ax.set_xscale("symlog", linthresh=10)
        ax.legend()
    elif k == 5:
        image = ax.pcolormesh(
            r["recovery_edges_ns"],
            r["density_gap_edges_ns"],
            r["density"].T,
            norm=LogNorm() if log_y and r["density"].any() else None,
        )
        plot.fig.colorbar(image, ax=ax, label="Recorded gaps")
        ax.set(xlabel="Nominal recovery (ns)", ylabel="Subsequent separation (ns)")
    elif k == 8:
        if r["tot_vs_rate"]:
            group = r["tot_vs_rate"]
            _heat(
                plot,
                ax,
                group,
                group["counts"],
                f"ToT group ({16 * r['settings']['tot_tick_ns']:g} ns each)",
            )
    else:
        values = [(key, v) for key, v in r["probabilities"].items() if v is not None]
        ax.bar([key.replace("_", "\n") for key, v in values], [v for key, v in values])
        ax.set_ylabel("Predicted P(≥1 trigger during recovery)")
    if log_y and k not in (5, 8, 9) and ax.dataLim.ymax > 0 and np.isfinite(ax.dataLim.ymax):
        ax.set_yscale("log")
    if not rows and k in (0, 6, 7, 8):
        ax.text(0.5, 0.5, "No known exposure", transform=ax.transAxes, ha="center")
