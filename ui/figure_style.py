"""Presentation settings shared by the preprocessor and calibration plots."""

import numpy as np


def plot_defaults():
    """Presentation-only settings, independent of calibration data."""
    return dict(
        width=10.0,
        height=7.0,
        fixed_canvas=False,
        dpi=200,
        transparent=False,
        crop=False,
        columns=0,
        order="",
        figure_title=None,
        font_family="",
        title_size=12.0,
        figure_title_size=14.0,
        label_size=10.0,
        tick_size=9.0,
        legend_size=8.0,
        colorbar_label_size=10.0,
        colorbar_tick_size=9.0,
        w_pad=0.04,
        h_pad=0.04,
        wspace=0.02,
        hspace=0.02,
        left=0.0,
        right=0.0,
        bottom=0.0,
        top=0.0,
        figure_color="",
        axes_color="",
        axes={},
        colorbars={},
    )


def series_key(handle, label):
    # Some series include live counts or peaks in their default legend label.
    return getattr(handle, "get_gid", lambda: None)() or label


def plot_axis_defaults():
    return dict(
        title=None,
        xlabel=None,
        ylabel=None,
        xscale="Auto",
        yscale="Auto",
        xmin="",
        xmax="",
        ymin="",
        ymax="",
        grid="Auto",
        legend="Auto",
        legend_loc="Auto",
        legend_title=None,
        legend_columns=0,
        legend_frame=True,
        legend_alpha=0.9,
        title_size=None,
        xlabel_size=None,
        ylabel_size=None,
        xtick_size=None,
        ytick_size=None,
        legend_size=None,
        xrotation=0.0,
        yrotation=0.0,
        linewidth=0.0,
        markersize=0.0,
        alpha=-1.0,
        series={},
    )


def plot_subplot_axes(fig, settings, nrows, ncols, count=None):
    """Create axes in scientific/semantic order, positioned in requested visual order.

    Never change layout engine after colorbars exist. Colorbars are created by the
    existing plotting routines, after these axes have been created.
    """
    n = nrows * ncols if count is None else count
    cols = settings["columns"] or ncols
    cols = max(1, min(n, cols))
    rows = (n + cols - 1) // cols if settings["columns"] else nrows
    try:
        order = [int(v.strip()) - 1 for v in settings["order"].split(",") if v.strip()]
    except ValueError:
        order = []
    if sorted(order) != list(range(n)):
        order = list(range(n))  # e.g. density scope changed from two panels to one
    fig.clear()
    grid = fig.add_gridspec(rows, cols)
    axes = [None] * n
    for slot, idx in enumerate(order):
        axes[idx] = fig.add_subplot(grid[slot // cols, slot % cols])
    return np.asarray(axes, dtype=object)


def plot_apply_style(fig, axes, settings):
    """Apply visual overrides after the original plot artists have been built."""
    from matplotlib import colormaps
    from matplotlib.colors import LogNorm, ListedColormap

    engine = fig.get_layout_engine()
    if engine is not None:
        engine.set(
            w_pad=settings["w_pad"],
            h_pad=settings["h_pad"],
            wspace=settings["wspace"],
            hspace=settings["hspace"],
            rect=(
                settings["left"],
                settings["bottom"],
                1 - settings["left"] - settings["right"],
                1 - settings["bottom"] - settings["top"],
            ),
        )
    # Preserve plot-specific defaults unless explicitly overridden.
    fig.set_facecolor(settings["figure_color"] or "white")
    if settings["figure_title"] is not None:
        fig.suptitle(settings["figure_title"])
    if fig._suptitle is not None:
        fig._suptitle.set_fontsize(settings["figure_title_size"])
    notices = []
    for i, ax in enumerate(axes):
        cfg = plot_axis_defaults() | settings["axes"].get(i, {})
        for field, setter in [
            ("title", ax.set_title),
            ("xlabel", ax.set_xlabel),
            ("ylabel", ax.set_ylabel),
        ]:
            if cfg[field] is not None:
                setter(cfg[field])
        ax.title.set_fontsize(cfg["title_size"] or settings["title_size"])
        ax.xaxis.label.set_fontsize(cfg["xlabel_size"] or settings["label_size"])
        ax.yaxis.label.set_fontsize(cfg["ylabel_size"] or settings["label_size"])
        ax.tick_params(
            axis="x",
            which="both",
            labelsize=cfg["xtick_size"] or settings["tick_size"],
            labelrotation=cfg["xrotation"],
        )
        ax.tick_params(
            axis="y",
            which="both",
            labelsize=cfg["ytick_size"] or settings["tick_size"],
            labelrotation=cfg["yrotation"],
        )
        ax.xaxis.get_offset_text().set_fontsize(cfg["xtick_size"] or settings["tick_size"])
        ax.yaxis.get_offset_text().set_fontsize(cfg["ytick_size"] or settings["tick_size"])
        if settings["axes_color"]:
            ax.set_facecolor(settings["axes_color"])
        for d in ("x", "y"):
            scale = cfg[d + "scale"]
            lo = cfg[d + "min"]
            hi = cfg[d + "max"]
            try:
                if scale != "Auto":
                    getattr(ax, "set_" + d + "scale")(scale.lower())
                if lo != "" or hi != "":
                    a, b = getattr(ax, "get_" + d + "lim")()
                    a = float(lo) if lo != "" else a
                    b = float(hi) if hi != "" else b
                    if getattr(ax, "get_" + d + "scale")() == "log" and (a <= 0 or b <= 0):
                        raise ValueError("logarithmic axis limits must be positive")
                    if not np.isfinite([a, b]).all() or a >= b:
                        raise ValueError("limits must be finite and increasing")
                    getattr(ax, "set_" + d + "lim")(a, b)
            except Exception as exc:
                notices.append(f"Panel {i+1}, {d}-axis: {exc}")
        if cfg.get("image_cmap"):
            for image in ax.images:
                if image.colorbar is None:
                    image.set_cmap(cfg["image_cmap"])
        if cfg["grid"] == "On":
            ax.grid(True, alpha=0.25)
        elif cfg["grid"] == "Off":
            ax.grid(False)
        handles, labels = ax.get_legend_handles_labels()
        old = ax.get_legend()
        had_legend = old is not None
        if cfg["linewidth"] > 0 or cfg["markersize"] > 0 or cfg["alpha"] >= 0:
            for artist in [*ax.lines, *ax.patches, *ax.collections]:
                # Leave image/color-mapped collections alone; style ordinary lines, patches and scatter.
                if getattr(artist, "colorbar", None) is not None:
                    continue
                if cfg["linewidth"] > 0 and hasattr(artist, "set_linewidth"):
                    artist.set_linewidth(cfg["linewidth"])
                if cfg["markersize"] > 0:
                    if hasattr(artist, "set_markersize"):
                        artist.set_markersize(cfg["markersize"])
                    elif hasattr(artist, "set_sizes"):
                        artist.set_sizes([cfg["markersize"] ** 2])
                if cfg["alpha"] >= 0:
                    artist.set_alpha(cfg["alpha"])
        shown = []
        shown_labels = []
        for h, l in zip(handles, labels):
            style = cfg["series"].get(series_key(h, l), {})
            if style.get("color"):
                if hasattr(h, "set_color"):
                    h.set_color(style["color"])
                elif hasattr(h, "set_edgecolor"):
                    h.set_edgecolor(style["color"])
            if style.get("linestyle") and hasattr(h, "set_linestyle"):
                h.set_linestyle(style["linestyle"])
            if style.get("marker") and hasattr(h, "set_marker"):
                h.set_marker(style["marker"])
            if style.get("visible", True):
                shown.append(h)
                shown_labels.append(style.get("label") if style.get("label") is not None else l)
        if cfg["legend"] == "Hide":
            if old is not None:
                old.remove()
        elif shown and (cfg["legend"] == "Show" or had_legend):
            # Default legend position is retained, except 'best' is deliberately avoided.
            loc = cfg["legend_loc"]
            if loc == "Auto":
                loc = getattr(old, "_loc", None) or "upper right"
            title = (
                cfg["legend_title"]
                if cfg["legend_title"] is not None
                else (old.get_title().get_text() if old else "")
            )
            if old is not None:
                old.remove()
            ax.legend(
                shown,
                shown_labels,
                loc=loc,
                fontsize=cfg["legend_size"] or settings["legend_size"],
                title=title,
                title_fontsize=cfg["legend_size"] or settings["legend_size"],
                ncols=cfg["legend_columns"] or getattr(old, "_ncols", 1),
                frameon=cfg["legend_frame"],
                framealpha=cfg["legend_alpha"],
            )
        elif old is not None:
            old.remove()
    colorbars = [getattr(a, "_colorbar", None) for a in fig.axes if a not in axes]
    for i, cb in enumerate(c for c in colorbars if c is not None):
        cfg = settings["colorbars"].get(i, {})
        if cfg.get("label") is not None:
            cb.set_label(cfg["label"])
        cb.ax.xaxis.label.set_fontsize(settings["colorbar_label_size"])
        cb.ax.yaxis.label.set_fontsize(settings["colorbar_label_size"])
        cb.ax.tick_params(which="both", labelsize=settings["colorbar_tick_size"])
        cb.ax.xaxis.get_offset_text().set_fontsize(settings["colorbar_tick_size"])
        cb.ax.yaxis.get_offset_text().set_fontsize(settings["colorbar_tick_size"])
        # Binary diagnostic maps retain their exact false/true color convention.
        if not isinstance(cb.mappable.cmap, ListedColormap) or cb.mappable.cmap.N != 2:
            if cfg.get("cmap"):
                cb.mappable.set_cmap(colormaps[cfg["cmap"]])
            if cfg.get("vmin", "") != "" or cfg.get("vmax", "") != "":
                try:
                    lo, hi = cb.mappable.get_clim()
                    lo = float(cfg["vmin"]) if cfg.get("vmin", "") != "" else lo
                    hi = float(cfg["vmax"]) if cfg.get("vmax", "") != "" else hi
                    if (
                        not np.isfinite([lo, hi]).all()
                        or lo >= hi
                        or (isinstance(cb.norm, LogNorm) and lo <= 0)
                    ):
                        raise ValueError("invalid color limits for this normalization")
                    # Density panels share the same Normalize instance, so range edits apply to both.
                    cb.mappable.set_clim(lo, hi)
                except Exception as exc:
                    notices.append(f"Colorbar {i+1}: {exc}")
            # Keep shared density panel colormaps identical.
            for a in axes:
                for m in [*a.images, *a.collections]:
                    if m is not cb.mappable and getattr(m, "norm", None) is cb.norm:
                        m.set_cmap(cb.mappable.cmap)
    if settings["font_family"]:
        from matplotlib.text import Text

        for artist in fig.findobj(match=Text):
            artist.set_fontfamily(settings["font_family"])
    return notices
