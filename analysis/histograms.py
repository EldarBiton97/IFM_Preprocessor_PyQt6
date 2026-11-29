"""Quality-control histograms for already-reconstructed Timepix3 photons.

This module only reads ProcessedData and calculates plot-ready counts:
  * calibrated photon-energy spectra (total, 1-pixel, 2-pixel, 3+-pixel),
  * neighboring-pixel time-difference distributions,
  * detector hit map and selected-photon timeline.

The reconstruction algorithm is never called or modified here. Adjusting
histogram widths and which curves are displayed therefore does not require
reprocessing raw .t3p packets.

All numerical function bodies are extracted unchanged from v1.4.1.
"""

from __future__ import annotations

import numpy as np

from core.models import ProcessedData
from analysis.timing_diagnostics import (
    NEIGHBOR_DT_FINE_BINS,
    NEIGHBOR_DT_FINE_STEP_NS,
    NEIGHBOR_DT_MAX_NS,
)

SENSOR_WIDTH = 512
SENSOR_HEIGHT = 256
MAX_PLOT_BINS = 10_000


def selected_bounds(data: ProcessedData, start_s: float, end_s: float):
    if not np.isfinite(start_s) or not np.isfinite(end_s) or end_s <= start_s:
        raise ValueError("Use finite export/preview times with end greater than start")
    first = int(np.searchsorted(data.toa_s, start_s, side="left"))
    last = int(np.searchsorted(data.toa_s, end_s, side="right"))
    return first, last


def validate_energy_bounds(energy_min_keV: float, energy_max_keV: float):
    if not np.isfinite(energy_min_keV) or not np.isfinite(energy_max_keV):
        raise ValueError("Energy limits must be finite numbers")
    if energy_max_keV <= energy_min_keV:
        raise ValueError("Energy maximum must be greater than energy minimum")


def plot_histogram_edges(start: float, stop: float, bin_width: float, label: str):
    """Fixed-width edges, with a possibly shorter final bin at the range limit."""
    if not all(np.isfinite(v) for v in (start, stop, bin_width)):
        raise ValueError(f"{label} limits and bin width must be finite")
    if stop <= start or bin_width <= 0.0:
        raise ValueError(f"{label} bin width must be positive")
    ratio = (stop - start) / bin_width
    nearest = round(ratio)
    n_bins = int(nearest if np.isclose(ratio, nearest, rtol=1e-9, atol=1e-10)
                 else np.ceil(ratio))
    if n_bins < 1 or n_bins > MAX_PLOT_BINS:
        raise ValueError(f"{label}: choose a bin width giving 1-{MAX_PLOT_BINS:,} bins")
    edges = start + np.arange(n_bins + 1, dtype=np.float64) * bin_width
    edges[-1] = stop
    if np.any(np.diff(edges) <= 0):
        raise ValueError(f"{label} bin width is too small for the chosen range")
    return edges


def rebin_neighbor_dt_histogram(data: ProcessedData, bin_width_ns: float):
    """Rebin recorded 1.5625-ns delta ticks without rereading T3P files."""
    edges = plot_histogram_edges(0.0, NEIGHBOR_DT_MAX_NS, bin_width_ns,
                                 "Time-walk")
    fine_counts = data.neighbor_dt_fine_counts
    if (len(fine_counts) == NEIGHBOR_DT_FINE_BINS
            and int(np.sum(fine_counts)) == int(np.sum(data.neighbor_dt_counts))):
        positions = np.arange(NEIGHBOR_DT_FINE_BINS) * NEIGHBOR_DT_FINE_STEP_NS
        weights = fine_counts
    else:
        # Compatibility for ProcessedData objects made before fine counts existed.
        positions = 0.5 * (data.neighbor_dt_edges_ns[:-1] + data.neighbor_dt_edges_ns[1:])
        weights = data.neighbor_dt_counts
    counts, _ = np.histogram(positions, bins=edges, weights=weights)
    return edges, counts


def photon_energy_mask(energies, bad_energy_pixels, energy_min_keV, energy_max_keV):
    """Select fully calibrated clusters by their summed energy, inclusively."""
    validate_energy_bounds(energy_min_keV, energy_max_keV)
    return (
        np.isfinite(energies)
        & (bad_energy_pixels == 0)
        & (energies >= energy_min_keV)
        & (energies <= energy_max_keV)
    )


def _find_peak_energy(edges_keV: np.ndarray, counts: np.ndarray) -> float | None:
    if counts.size == 0 or np.max(counts) == 0:
        return None
    centers = 0.5 * (edges_keV[:-1] + edges_keV[1:])
    idx = int(np.argmax(counts))
    return float(centers[idx])


def compute_qc(
    data: ProcessedData,
    start_s: float,
    end_s: float,
    timeline_bin_s: float,
    energy_min_keV: float,
    energy_max_keV: float,
    energy_bins: int = 180,
    energy_bin_width_keV: float | None = None,
    neighbor_dt_bin_width_ns: float = 2.0,
):
    """Build all four quality-control plots' numerical data from photon events.

    The energy histogram has four curves: total, single-pixel, double-pixel
    and 3+-pixel clusters. A future PyQt6 checkbox can show/hide each curve
    without altering these counts or the reconstructed photon energies.

    The selected photon-energy range also filters the detector image and
    photon timeline; the neighbor delta-t histogram uses the originally
    measured all-hit timing distribution, independent of this energy cut.
    """
    if not np.isfinite(timeline_bin_s) or timeline_bin_s <= 0.0:
        raise ValueError("Timeline bin width must be finite and positive")
    first, last = selected_bounds(data, start_s, end_s)
    times = data.toa_s[first:last]
    energies = data.energy_keV[first:last]
    bad_energy = data.bad_energy_pixels[first:last]
    sizes = data.cluster_size[first:last]
    x = data.x[first:last]
    y = data.y[first:last]
    selection_mask = photon_energy_mask(
        energies, bad_energy, energy_min_keV, energy_max_keV
    )

    number_of_bins = max(1, int(np.ceil((end_s - start_s) / timeline_bin_s)))
    timeline_edges = start_s + np.arange(number_of_bins + 1) * timeline_bin_s
    timeline_edges[-1] = max(timeline_edges[-1], end_s)
    timeline_counts, _ = np.histogram(times[selection_mask], bins=timeline_edges)

    good_energy = np.isfinite(energies) & (bad_energy == 0)
    if energy_bin_width_keV is None:
        energy_edges = np.linspace(energy_min_keV, energy_max_keV,
                                   max(10, int(energy_bins)) + 1)
    else:
        energy_edges = plot_histogram_edges(energy_min_keV, energy_max_keV,
                                            energy_bin_width_keV, "Energy spectrum")
    energy_counts, energy_edges = np.histogram(
        energies[selection_mask],
        bins=energy_edges,
    )
    singlet_counts, _ = np.histogram(
        energies[selection_mask & (sizes == 1)],
        bins=energy_edges,
    )
    doublet_counts, _ = np.histogram(
        energies[selection_mask & (sizes == 2)],
        bins=energy_edges,
    )
    multiplet_counts, _ = np.histogram(
        energies[selection_mask & (sizes >= 3)],
        bins=energy_edges,
    )
    neighbor_edges, neighbor_counts = rebin_neighbor_dt_histogram(
        data, neighbor_dt_bin_width_ns
    )

    hit_map, _, _ = np.histogram2d(
        x[selection_mask],
        y[selection_mask],
        bins=[SENSOR_WIDTH, SENSOR_HEIGHT],
        range=[[0, SENSOR_WIDTH], [0, SENSOR_HEIGHT]],
    )
    selected_count = int(np.count_nonzero(selection_mask))
    good_energy_count = int(np.count_nonzero(good_energy))
    return {
        "first": first,
        "last": last,
        "timeline_edges_s": timeline_edges,
        "timeline_counts": timeline_counts,
        "energy_edges_keV": energy_edges,
        "energy_counts": energy_counts,
        "energy_counts_singlet": singlet_counts,
        "energy_counts_doublet": doublet_counts,
        "energy_counts_multiplet": multiplet_counts,
        "neighbor_dt_edges_ns": neighbor_edges,
        "neighbor_dt_counts": neighbor_counts,
        "peak_total_keV": _find_peak_energy(energy_edges, energy_counts),
        "peak_singlet_keV": _find_peak_energy(energy_edges, singlet_counts),
        "peak_doublet_keV": _find_peak_energy(energy_edges, doublet_counts),
        "peak_multiplet_keV": _find_peak_energy(energy_edges, multiplet_counts),
        "hit_map": hit_map,
        "selection_mask": selection_mask,
        "time_window_photons": last - first,
        "selected_photons": selected_count,
        "good_energy_photons": good_energy_count,
        "invalid_energy_photons": last - first - good_energy_count,
        "out_of_range_photons": good_energy_count - selected_count,
        "image_photons": selected_count,
    }


