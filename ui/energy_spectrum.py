"""Matplotlib-only exact-size spectrum rendering (also usable with Agg)."""
from __future__ import annotations

import numpy as np
from matplotlib import colormaps
from matplotlib.colors import to_hex


def curve_style(size):
    """Stable color/dash mapping independent of which sizes are enabled."""
    i = int(size) - 1
    return to_hex(colormaps['tab20']((i % 20) / 19)), ('-', '--', ':', '-.')[(i // 20) % 4]


def draw_exact_energy(axis, qc, context, shown_curves, log_counts=False):
    exact = qc['exact_cluster_spectra']
    edges = qc['energy_edges_keV']
    centers = .5*(edges[:-1]+edges[1:])
    positive = False
    lines = 0
    if 'total' in shown_curves:
        peak = qc['peak_total_keV']
        label = 'Total' + (f' (peak {peak:.1f} keV)' if peak is not None else '')
        counts = qc['energy_counts']
        positive |= bool(np.any(counts > 0))
        axis.step(centers, counts, where='mid', color='#1f618d', linewidth=1.8, label=label, gid='total')
        lines += 1
    for row in exact['rows']:
        size = row['size']
        if f'size:{size}' not in shown_curves:
            continue
        counts = exact['histograms'].get(size)
        if counts is None:
            counts = np.zeros(len(centers), dtype=np.int64)
        positive |= bool(np.any(counts > 0))
        color, linestyle = curve_style(size)
        axis.step(centers, counts, where='mid', linewidth=1.1, color=color, linestyle=linestyle,
                  gid=f'size-{size}', label=f'{size} hit{"s" if size != 1 else ""} (n={row["selected_count"]:,})')
        lines += 1
    axis.set_xlim(context['energy_min_keV'], context['energy_max_keV'])
    if log_counts and positive:
        axis.set_yscale('log', nonpositive='mask')
    elif log_counts:
        axis.text(.5, .9, 'No positive counts for log scale', ha='center', transform=axis.transAxes)
    if lines:
        # The scrollable selection table identifies every size when many curves
        # are visible. Avoid a legend occupying the entire plotting area.
        if lines <= 18:
            axis.legend(loc='upper right', fontsize=8, ncols=1 if lines <= 9 else 2)
        else:
            axis.text(.01, .98, f'{lines} curves shown; select fewer for a legend',
                      transform=axis.transAxes, va='top', fontsize=9)
    else:
        axis.text(.5, .5, 'Select Total or cluster sizes in the table',
                  ha='center', va='center', transform=axis.transAxes)
