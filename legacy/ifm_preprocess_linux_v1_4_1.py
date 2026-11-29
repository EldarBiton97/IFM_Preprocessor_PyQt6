"""
IFM one-time preprocessor and parsed-event exporter.

This program performs the expensive operations only once:

1. Parse selected trigger-free AdvaPIX acquisitions, or all acquisitions in a folder.
2. Unwrap each selected acquisition and align its ToA (contiguous active exposure by default,
   or wall-clock .info start time).
3. Convert pixel ToT to energy with the detector XML calibration (with optional hardware-threshold
   fallback for low-ToT skirt pixels).
4. Measure the adjacent-pixel time-walk distribution (0-500 ns) and merge charge-sharing pixels
   into reconstructed photon clusters.
5. Show four lightweight quality-control (QC) plots of the export selection:
   - Detector 2D Hit Map
   - Selected-Photon Flux Timeline (with file stitch markers)
   - Adjacent-Pixel Time-Walk Delta-t Histogram (with charge-window cursors)
   - Calibrated Cluster-Energy Spectrum decomposed by Cluster Size (1-px, 2-px, 3+ px)
6. Export photons in the selected time and reconstructed-energy intervals.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import queue
import re
import threading
import time
import traceback
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk
import h5py
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from numba import get_num_threads, njit, prange, set_num_threads


APP_NAME = "IFM One-Time Preprocessor"
APP_VERSION = "1.4.1"
FORMAT_NAME = "IFM parsed photon events"
FORMAT_VERSION = "1.1"
SENSOR_WIDTH = 512
SENSOR_HEIGHT = 256
TICK_RATE_HZ = 40_000_000.0
ROLLOVER_PERIOD_TICKS = 268_435_456.0
ROLLOVER_PERIOD_S = ROLLOVER_PERIOD_TICKS / TICK_RATE_HZ
NEIGHBOR_DT_MAX_NS = 500.0
NEIGHBOR_DT_BINS = 250
NEIGHBOR_DT_FINE_STEP_NS = 1.5625
NEIGHBOR_DT_FINE_BINS = int(round(NEIGHBOR_DT_MAX_NS / NEIGHBOR_DT_FINE_STEP_NS)) + 1
MAX_PLOT_BINS = 10_000


def natural_sort_key(value: str):
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", value)
    ]


def sha256_file(path: str, block_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(block_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _unwrap_28bit_ticks(
    raw_ticks,
    period: float = ROLLOVER_PERIOD_TICKS,
    last_raw: float | None = None,
    current_cycles: int = 0,
):
    raw_ticks = np.asarray(raw_ticks, dtype=np.float64)
    if raw_ticks.size == 0:
        return raw_ticks.copy(), last_raw, current_cycles

    if last_raw is not None:
        deltas = np.diff(np.insert(raw_ticks, 0, last_raw))
    else:
        deltas = np.diff(raw_ticks)

    half_period = period / 2.0
    roll_forward = (deltas < -half_period).astype(np.int64)
    roll_backward = (deltas > half_period).astype(np.int64)

    cycles = np.zeros(raw_ticks.size, dtype=np.int64)
    if last_raw is not None:
        cycles = np.cumsum(roll_forward - roll_backward) + current_cycles
    else:
        cycles[1:] = np.cumsum(roll_forward - roll_backward)
        cycles += current_cycles

    unwrapped = raw_ticks + cycles * period
    return unwrapped, float(raw_ticks[-1]), int(cycles[-1])


def load_daq_h5(filepath: str | None, progress_callback=None):
    """Extract sparse PX5 timestamps from a dense counts-per-bin HDF5 file."""
    if not filepath or not os.path.exists(filepath):
        return np.array([], dtype=np.float64), 0.0

    event_parts = []
    with h5py.File(filepath, "r") as handle:
        if "px5CountsPerBin" not in handle:
            raise KeyError(f"px5CountsPerBin is missing from {filepath}")
        dataset = handle["px5CountsPerBin"]
        bin_s = float(handle.attrs["bin_s"])
        n_bins = int(dataset.shape[0])
        duration_s = n_bins * bin_s
        chunk_size = 10_000_000

        for chunk_start in range(0, n_bins, chunk_size):
            chunk = dataset[chunk_start : chunk_start + chunk_size]
            nonzero = np.flatnonzero(chunk)
            if nonzero.size:
                counts = chunk[nonzero]
                times = (nonzero + chunk_start).astype(np.float64) * bin_s
                if np.any(counts > 1):
                    times = np.repeat(times, counts.astype(np.int64))
                event_parts.append(times)
            if progress_callback is not None and n_bins > chunk_size:
                fraction = min(1.0, (chunk_start + len(chunk)) / n_bins)
                progress_callback(f"PX5 sparse extraction: {fraction:.0%}")

    if event_parts:
        return np.concatenate(event_parts), duration_s
    return np.array([], dtype=np.float64), duration_s


def load_calibration_matrices(xml_filepath: str):
    tree = ET.parse(xml_filepath)
    root = tree.getroot()
    matrices = {}
    for parameter in ("caliba", "calibb", "calibc", "calibt"):
        tags = root.findall(f".//{parameter}")
        if not tags:
            raise ValueError(f"Calibration XML contains no {parameter} entries")
        arrays = [
            np.frombuffer(base64.b64decode(tag.text.strip()), dtype=np.float64)
            for tag in tags
        ]
        matrices[parameter] = np.concatenate(arrays)

    lengths = {key: len(value) for key, value in matrices.items()}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"Calibration arrays have different lengths: {lengths}")
    if lengths["caliba"] < 131_072:
        raise ValueError(
            "Calibration does not cover both active 256x256 Timepix3 chips"
        )
    return (
        matrices["caliba"],
        matrices["calibb"],
        matrices["calibc"],
        matrices["calibt"],
    )


@njit(cache=True)
def map_matrix_idx(matrix_idx):
    chip_id = matrix_idx // 65_536
    local_idx = matrix_idx % 65_536
    local_x = local_idx // 256
    local_y = local_idx % 256
    if chip_id == 0:
        return float(local_x), float(255 - local_y), chip_id, True
    if chip_id == 1:
        return float(511 - local_x), float(local_y), chip_id, True
    return -1.0, -1.0, chip_id, False


@njit(cache=True)
def calculate_energy_safe(tot, calibration_a, calibration_b, calibration_c, calibration_t):
    if calibration_a == 0.0 or tot <= 0.0:
        return np.nan
    coefficient_b = calibration_b - calibration_a * calibration_t - tot
    coefficient_c = tot * calibration_t - calibration_b * calibration_t - calibration_c
    discriminant = (
        coefficient_b * coefficient_b
        - 4.0 * calibration_a * coefficient_c
    )
    if discriminant < 0.0:
        return np.nan

    root = np.sqrt(discriminant)
    energy_1 = (-coefficient_b + root) / (2.0 * calibration_a)
    energy_2 = (-coefficient_b - root) / (2.0 * calibration_a)
    minimum_energy = max(0.0, calibration_t)

    # For standard positive-slope gain (calibration_a > 0), the rising physical
    # branch above the asymptote calibration_t is the upper root energy_1.
    if calibration_a > 0.0:
        if np.isfinite(energy_1) and energy_1 > minimum_energy:
            return energy_1
        if np.isfinite(energy_2) and energy_2 > minimum_energy:
            return energy_2
        return np.nan

    best = np.nan
    if np.isfinite(energy_1) and energy_1 > minimum_energy:
        best = energy_1
    if np.isfinite(energy_2) and energy_2 > minimum_energy:
        if np.isnan(best):
            best = energy_2
    return best


def default_cpu_workers():
    """Use physical cores available to this process on Linux."""
    try:
        allowed = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        allowed = list(range(os.cpu_count() or 1))
    cores = set()
    try:
        for cpu in allowed:
            topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
            package = (topology / "physical_package_id").read_text().strip()
            core = (topology / "core_id").read_text().strip()
            cores.add((package, core))
        return max(1, len(cores))
    except OSError:
        return max(1, len(allowed))


@njit(cache=True, parallel=True)
def _calibrate_pixels(
    tot_array,
    matrix_idx_array,
    calibration_a,
    calibration_b,
    calibration_c,
    calibration_t,
    fallback_threshold_keV,
):
    event_count = len(tot_array)
    x_all = np.empty(event_count, dtype=np.float64)
    y_all = np.empty(event_count, dtype=np.float64)
    energy_all = np.empty(event_count, dtype=np.float64)
    chip_all = np.empty(event_count, dtype=np.int32)
    valid_geometry = np.zeros(event_count, dtype=np.bool_)
    valid_energy = np.zeros(event_count, dtype=np.bool_)

    for event_index in prange(event_count):
        matrix_idx = matrix_idx_array[event_index]
        tot = tot_array[event_index]
        x, y, chip_id, geometry_ok = map_matrix_idx(matrix_idx)
        x_all[event_index] = x
        y_all[event_index] = y
        chip_all[event_index] = chip_id
        energy_all[event_index] = np.nan
        if not geometry_ok or tot <= 0.0:
            continue
        valid_geometry[event_index] = True
        energy = calculate_energy_safe(
            tot,
            calibration_a[matrix_idx],
            calibration_b[matrix_idx],
            calibration_c[matrix_idx],
            calibration_t[matrix_idx],
        )
        if not np.isnan(energy):
            energy_all[event_index] = energy
            valid_energy[event_index] = True
        elif (
            fallback_threshold_keV > 0.0
            and calibration_a[matrix_idx] != 0.0
            and tot <= 15.0
        ):
            # Low-ToT skirt pixel near comparator turn-on where hyperbola inversion
            # has negative discriminant: assign hardware comparator threshold energy.
            energy_all[event_index] = fallback_threshold_keV
            valid_energy[event_index] = True
    return x_all, y_all, energy_all, chip_all, valid_geometry, valid_energy


@njit(cache=True)
def _compute_neighbor_dt_histogram(
    time_array,
    x_all,
    y_all,
    chip_all,
    valid_geometry,
    max_dt_ns=NEIGHBOR_DT_MAX_NS,
    n_bins=NEIGHBOR_DT_BINS,
):
    """Return legacy 2-ns bins and fine ToA-tick counts for flexible QC plots."""
    counts = np.zeros(n_bins, dtype=np.int64)
    fine_counts = np.zeros(NEIGHBOR_DT_FINE_BINS, dtype=np.int64)
    event_count = len(time_array)
    max_dt_s = max_dt_ns * 1e-9
    bin_scale = n_bins / max_dt_ns

    for i in range(event_count):
        if not valid_geometry[i]:
            continue
        t_i = time_array[i]
        x_i = x_all[i]
        y_i = y_all[i]
        c_i = chip_all[i]
        j = i + 1
        while j < event_count:
            dt_s = time_array[j] - t_i
            if dt_s > max_dt_s:
                break
            if valid_geometry[j] and chip_all[j] == c_i:
                dx = abs(x_all[j] - x_i)
                dy = abs(y_all[j] - y_i)
                if dx <= 1.0 and dy <= 1.0 and not (dx == 0.0 and dy == 0.0):
                    dt_ns = dt_s * 1e9
                    if dt_ns >= 0.0:
                        bin_idx = int(dt_ns * bin_scale)
                        if bin_idx >= n_bins:
                            bin_idx = n_bins - 1
                        counts[bin_idx] += 1
                        # Raw ToA/FToA differences are quantized to 1.5625 ns.
                        # Retaining each tick lets us change plot bins without
                        # rereading the large T3P files or interpolating counts.
                        fine_idx = int(np.floor(dt_ns / NEIGHBOR_DT_FINE_STEP_NS + 0.5))
                        if fine_idx >= NEIGHBOR_DT_FINE_BINS:
                            fine_idx = NEIGHBOR_DT_FINE_BINS - 1
                        fine_counts[fine_idx] += 1
            j += 1
    return counts, fine_counts


def estimate_recommended_charge_window_ns(
    dt_edges_ns: np.ndarray,
    dt_counts: np.ndarray,
    default_ns: float = 150.0,
) -> float:
    """Estimate the 99.5% time-walk cutoff above the accidental coincidence floor."""
    if dt_counts.size == 0 or np.sum(dt_counts) < 50:
        return default_ns
    centers = 0.5 * (dt_edges_ns[:-1] + dt_edges_ns[1:])
    tail_mask = centers >= 350.0
    floor_per_bin = float(np.median(dt_counts[tail_mask])) if np.any(tail_mask) else 0.0
    excess = np.maximum(0.0, dt_counts.astype(np.float64) - floor_per_bin)
    signal_mask = centers <= 350.0
    total_excess = float(np.sum(excess[signal_mask]))
    if total_excess <= 25.0:
        return default_ns
    cumulative = np.cumsum(excess[signal_mask]) / total_excess
    idx = int(np.searchsorted(cumulative, 0.995, side="left"))
    signal_edges = dt_edges_ns[1:][signal_mask]
    knee_ns = float(signal_edges[min(idx, len(signal_edges) - 1)])
    # Round up to nearest 5 ns and clamp to physical CdTe range [80, 260] ns.
    rounded_ns = float(np.ceil(knee_ns / 5.0) * 5.0)
    return float(np.clip(rounded_ns, 80.0, 260.0))


# Optional photon timing diagnostics. These observe finalized clusters only.
TIMING_DIAGNOSTICS_VERSION = "1.0"
TIMING_SIZE_LABELS = ("1_pixel", "2_pixels", "3_pixels", "4_or_more_pixels")
TIMING_GROUP_LABELS = ("2_pixels", "3_or_more_pixels")


@dataclass(frozen=True)
class PhotonTimingConfig:
    """Selection is frozen at reconstruction time; no correction is inferred."""

    start_s: float = 0.0
    end_s: float = 1200.0
    energy_min_keV: float = 0.0
    energy_max_keV: float = 60.0
    energy_edges_keV: tuple = tuple(float(x) for x in range(0, 61, 2))
    histogram_step_ns: float = 1.5625
    min_clusters_per_bin: int = 100
    reference_examples_per_section: int = 16

    def validate(self, maximum_span_ns):
        values = (self.start_s, self.end_s, self.energy_min_keV,
                  self.energy_max_keV, self.histogram_step_ns, maximum_span_ns)
        if not all(np.isfinite(v) for v in values):
            raise ValueError("Photon timing limits and histogram step must be finite.")
        if self.end_s <= self.start_s or self.energy_max_keV <= self.energy_min_keV:
            raise ValueError("Photon timing end/maximum must exceed start/minimum.")
        edges = np.asarray(self.energy_edges_keV, dtype=np.float64)
        if (edges.ndim != 1 or not 2 <= len(edges) <= 257
                or not np.all(np.isfinite(edges)) or np.any(np.diff(edges) <= 0)):
            raise ValueError("Use 2-257 finite, strictly increasing pixel-energy edges.")
        if self.histogram_step_ns <= 0 or maximum_span_ns <= 0:
            raise ValueError("Photon timing histogram step and maximum span must be positive.")
        if np.ceil(maximum_span_ns / self.histogram_step_ns) > 4096:
            raise ValueError("Timing histogram has over 4096 positive bins; increase its step.")
        if (not isinstance(self.min_clusters_per_bin, (int, np.integer))
                or self.min_clusters_per_bin < 2):
            raise ValueError("Minimum independent clusters per energy bin must be at least 2.")
        if not 0 <= self.reference_examples_per_section <= 32:
            raise ValueError("Reference examples per section must be between 0 and 32.")


def _new_timing_state(config, maximum_span_ns):
    config.validate(maximum_span_ns)
    k = int(np.ceil(maximum_span_ns / config.histogram_step_ns))
    n = len(config.energy_edges_keV) - 1
    # Two populations: all reconstructed clusters, then the exact export energy rule.
    # Arrays are private to each reconstruction worker; no atomics or shared writes.
    return (
        np.zeros((2, 4), dtype=np.int64),                 # 0 size counts
        np.zeros((2, 4, k + 1), dtype=np.int64),          # 1 cluster spans
        np.zeros((2, 2, 2 * k + 1), dtype=np.int64),      # 2 earliest - max energy
        np.zeros((2, 2, n, 2 * k + 1), dtype=np.int64),   # 3 pixel delay density
        np.zeros((2, 2, n), dtype=np.int64),              # 4 distinct clusters/bin
        np.zeros((2, 2, n + 2), dtype=np.int64),          # 5 reference energy
        np.zeros((2, 2, 2), dtype=np.int64),              # 6 pixel under/overflow
        np.zeros((2, 8), dtype=np.int64),                 # 7 audit counters
        np.zeros((2, 4), dtype=np.float64),              # 8 exact max span
        np.full(n, -1, dtype=np.int64),                  # 9 worker scratch markers
        np.zeros((config.reference_examples_per_section, 8), dtype=np.float64),
        np.zeros(1, dtype=np.int64),                     # 11 example count
    )


@njit(cache=True)
def _timing_energy_bin(energy, edges):
    # [left, right), except the final upper edge is included.
    if energy < edges[0]:
        return -1
    if energy > edges[-1]:
        return len(edges) - 1
    return min(np.searchsorted(edges, energy, side="right") - 1, len(edges) - 2)


@njit(cache=True)
def _observe_photon_timing(state, edges, parameters, cluster_queue, cluster_size,
                           time_array, energy_all, chip_all, cluster_min_time,
                           cluster_max_time, cluster_energy, bad_energy_count,
                           cluster_number):
    """Read-only observer; parameters are local selection, energy limits, step, offset,
    and fallback threshold (zero when disabled). Nothing returned to reconstruction.
    """
    start, end, emin, emax, step, offset, threshold = parameters
    aligned_min = cluster_min_time + offset
    if aligned_min < start or aligned_min > end:
        return
    counts, spans, earliest, delays, distinct, reference, outside, audit, maxima, seen, examples, used = state
    category = min(cluster_size, 4) - 1
    span_ns = (cluster_max_time - cluster_min_time) * 1e9
    k = spans.shape[2] - 1
    span_bin = min(k, max(0, int(np.floor(span_ns / step + 0.5))))
    selected = (bad_energy_count == 0 and np.isfinite(cluster_energy)
                and emin <= cluster_energy <= emax)
    populations = 2 if selected else 1
    for p in range(populations):
        counts[p, category] += 1
        spans[p, category, span_bin] += 1
        maxima[p, category] = max(maxima[p, category], span_ns)
        if bad_energy_count:
            audit[p, 0] += 1  # incomplete-energy clusters, any size
    if cluster_size < 2:
        return
    if bad_energy_count:
        for p in range(populations):
            audit[p, 1] += 1  # exclude incomplete multiplets from energy timing
        return
    group = 0 if cluster_size == 2 else 1
    ref = cluster_queue[0]
    threshold_pixels = 0
    for q in range(cluster_size):
        idx = cluster_queue[q]
        # Equal-energy ties use earliest ToA, then smallest sorted-hit index.
        if (energy_all[idx] > energy_all[ref]
                or (energy_all[idx] == energy_all[ref]
                    and (time_array[idx] < time_array[ref]
                         or (time_array[idx] == time_array[ref] and idx < ref)))):
            ref = idx
        if threshold > 0 and energy_all[idx] == threshold:
            threshold_pixels += 1
    tref = time_array[ref]
    eref = energy_all[ref]
    reference_bin = _timing_energy_bin(eref, edges) + 1
    earliest_ns = (cluster_min_time - tref) * 1e9
    first_bin = min(2 * k, max(0, k + int(np.floor(earliest_ns / step + 0.5))))
    for p in range(populations):
        audit[p, 2] += 1  # eligible multiplets
        audit[p, 3] += threshold_pixels
        audit[p, 4] += int(threshold_pixels > 0)
        audit[p, 5 + int(chip_all[ref])] += 1
        audit[p, 7] += int(earliest_ns < 0.0)
        earliest[p, group, first_bin] += 1
        reference[p, group, reference_bin] += 1
    if used[0] < len(examples):
        row = used[0]
        examples[row, 0] = tref  # acquisition-local seconds, before stitching
        examples[row, 1] = eref
        examples[row, 2] = earliest_ns
        examples[row, 3] = cluster_energy
        examples[row, 4] = cluster_size
        examples[row, 5] = chip_all[ref]
        examples[row, 6] = int(selected)
        examples[row, 7] = span_ns
        used[0] += 1
    for q in range(cluster_size):
        idx = cluster_queue[q]
        if idx == ref:
            continue
        b = _timing_energy_bin(energy_all[idx], edges)
        if b < 0 or b >= delays.shape[2]:
            for p in range(populations):
                outside[p, group, 0 if b < 0 else 1] += 1
            continue
        delay_ns = (time_array[idx] - tref) * 1e9
        d = min(2 * k, max(0, k + int(np.floor(delay_ns / step + 0.5))))
        for p in range(populations):
            delays[p, group, b, d] += 1
            if seen[b] != cluster_number:
                distinct[p, group, b] += 1
        seen[b] = cluster_number


class PhotonTimingAccumulator:
    """Fixed histograms plus at most 128 reference examples for the whole run."""

    def __init__(self, config, maximum_span_ns):
        self.config = config
        self.maximum_span_ns = maximum_span_ns
        self.state = _new_timing_state(config, maximum_span_ns)
        self.examples = []
        self.acquisitions = []

    def merge_section(self, state, acquisition_index, offset_s):
        for i in range(8):
            self.state[i][...] += state[i]
        np.maximum(self.state[8], state[8], out=self.state[8])
        for row in state[10][:int(state[11][0])]:
            if len(self.examples) >= 128:
                break
            self.examples.append(dict(
                acquisition_index=acquisition_index,
                reference_toa_local_s=float(row[0]),
                reference_toa_aligned_s=float(row[0] + offset_s),
                reference_energy_keV=float(row[1]),
                earliest_minus_reference_ns=float(row[2]),
                cluster_energy_keV=float(row[3]), cluster_size=int(row[4]),
                chip_id=int(row[5]), passes_energy_selection=bool(row[6]),
                cluster_span_ns=float(row[7]),
            ))


def _timing_quantiles(counts, centers, levels):
    total = int(np.sum(counts))
    if not total:
        return {str(q): None for q in levels}
    cumulative = np.cumsum(counts)
    return {str(q): float(centers[min(len(centers) - 1, int(np.searchsorted(
        cumulative, max(1, int(np.ceil(total * q / 100.0))), side="left")))])
        for q in levels}


def photon_timing_report(data):
    accumulator = data.photon_timing
    if accumulator is None:
        raise ValueError("Photon Timing Diagnostics were not enabled for this reconstruction.")
    config, state = accumulator.config, accumulator.state
    counts, spans, earliest, delays, distinct, reference, outside, audit, maxima = state[:9]
    step = config.histogram_step_ns
    span_centers = np.arange(spans.shape[-1]) * step
    delay_centers = (np.arange(delays.shape[-1]) - spans.shape[-1] + 1) * step
    edges = np.asarray(config.energy_edges_keV)
    warnings = [
        "Relative intra-cluster timing only: no external photon-arrival reference is available.",
        "Cluster membership is conditioned on the charge-sharing window and maximum span; tails are censored and accidental coincidences can be merged.",
        "Energy-dependent delays mix electronic time walk, charge transport/induction, pixel offsets and possible accidental coincidences. The highest-energy pixel is not a true arrival-time reference.",
        "Single-pixel spans are identically zero and do not measure single-photon timing resolution.",
        "The two chips are pooled; no inter-chip offset or inter-chip timing resolution can be inferred from same-chip clusters.",
        "No timing correction, physical fit, interpolation, or minimum occupancy window is inferred. A 10.4 ns integration window is not validated by these diagnostics.",
        "Percentile bands describe measured spread, not confidence intervals. Multiple pixel pairs from one cluster are correlated.",
    ]
    if data.skirt_threshold_fallback_applied:
        warnings.append("Low-ToT threshold fallback is enabled: assigned threshold energies can form artificial energy-bin features. At-threshold counts include exact-threshold calibrated pixels and are not an exact fallback count.")
    populations = {}
    for p, name in enumerate(("before_energy_selection", "after_energy_selection")):
        total = int(counts[p].sum())
        sizes = {}
        for c, label in enumerate(TIMING_SIZE_LABELS):
            n = int(counts[p, c])
            sizes[label] = dict(count=n, fraction=n / total if total else None,
                span_percentiles_ns=_timing_quantiles(spans[p, c], span_centers, (50, 90, 95, 99, 99.5)),
                maximum_observed_span_ns=float(maxima[p, c]) if n else None,
                upper_0_5_percent_expected_count=n * 0.005,
                histogram_counts=spans[p, c].tolist())
            if n < 2000:
                warnings.append(f"{name}/{label}: {n} clusters; fewer than 10 expected observations in the upper 0.5% tail. Extreme percentiles are descriptive only.")
        groups = {}
        for g, label in enumerate(TIMING_GROUP_LABELS):
            rows = []
            for b in range(len(edges) - 1):
                n = int(delays[p, g, b].sum())
                nc = int(distinct[p, g, b])
                sufficient = nc >= config.min_clusters_per_bin
                rows.append(dict(low_keV=float(edges[b]), high_keV=float(edges[b + 1]),
                    pixel_pairs=n, distinct_clusters=nc, sufficient_statistics=sufficient,
                    delay_percentiles_ns=_timing_quantiles(delays[p, g, b], delay_centers, (5, 16, 50, 84, 95))
                    if sufficient else {str(q): None for q in (5, 16, 50, 84, 95)}))
            low_bins = sum(not r["sufficient_statistics"] for r in rows)
            if low_bins:
                warnings.append(f"{name}/{label}: {low_bins}/{len(rows)} energy bins have fewer than {config.min_clusters_per_bin} distinct clusters; their delay percentiles are suppressed.")
            groups[label] = dict(energy_bins=rows,
                reference_energy_histogram_with_underflow_overflow=reference[p, g].tolist(),
                other_pixel_energy_underflow=int(outside[p, g, 0]),
                other_pixel_energy_overflow=int(outside[p, g, 1]),
                earliest_minus_reference_percentiles_ns=_timing_quantiles(earliest[p, g], delay_centers, (0.5, 1, 5, 50, 95, 99, 99.5)),
                earliest_minus_reference_histogram_counts=earliest[p, g].tolist())
        if not total:
            warnings.append(f"{name}: empty population; fractions and percentiles are null.")
        if int(outside[p].sum()):
            warnings.append(f"{name}: {int(outside[p].sum())} other pixels lie outside the configured energy bins; expand the edges to include them.")
        populations[name] = dict(total_reconstructed_photons=total, cluster_sizes=sizes,
            incomplete_energy_clusters=int(audit[p, 0]),
            incomplete_energy_multiplets_excluded_from_energy_timing=int(audit[p, 1]),
            eligible_multiplets=int(audit[p, 2]),
            exact_threshold_energy_pixels_in_eligible_multiplets=int(audit[p, 3]),
            eligible_multiplets_with_exact_threshold_energy=int(audit[p, 4]),
            eligible_multiplets_by_chip={"0": int(audit[p, 5]), "1": int(audit[p, 6])},
            eligible_multiplets_with_earliest_before_reference=int(audit[p, 7]),
            energy_timing=groups)
    acquisitions = []
    for i, a in enumerate(data.acquisition_metadata):
        fields = a.get("metadata", {})
        acquisitions.append(dict(index=i, filename=a["filename"],
            offset_s=a["offset_s"], configured_duration_s=a["configured_duration_s"],
            sensor_bias_V=fields.get("HV"), threshold_keV=a.get("threshold_keV"),
            threshold_source=("Acquisition .info Threshold" if "Threshold" in fields
                              else "Existing preprocessor default; threshold was not recorded"),
            detector_board=fields.get("ChipboardID"), interface=fields.get("Interface"),
            raw_pixel_records=a.get("diagnostics", {}).get("valid_pixel_records"),
            diagnostic_clusters_by_population=accumulator.acquisitions[i] if i < len(accumulator.acquisitions) else None))
        for warning in a.get("diagnostics", {}).get("warnings", []):
            warnings.append(f"Acquisition {a['filename']}: {warning}")
    return dict(schema="ifm.photon_timing_diagnostics", schema_version=TIMING_DIAGNOSTICS_VERSION,
        preprocessor_version=APP_VERSION, acquisitions=acquisitions,
        detector_context=dict(nominal_toa_increment_ns=1.5625,
            sensor_material="CdTe (user supplied)", sensor_thickness_mm=None,
            sensor_thickness_note="Approximately 1 mm suggested by user, not verified by acquisition metadata.",
            beam_energy_keV=26.5, beam_energy_source="User-supplied experiment context; not measured here"),
        reconstruction=dict(charge_sharing_window_ns=data.charge_window_ns,
            maximum_cluster_span_ns=data.maximum_span_ns,
            span_rejected_links=data.span_rejected_links,
            span_rejected_links_scope="All processed acquisitions; attempted links, not photons",
            timeline_mode=data.timeline_mode,
            threshold_fallback_enabled=data.skirt_threshold_fallback_applied,
            calibration_sha256=data.calibration_sha256,
            timestamp_definition="Unmodified earliest constituent-pixel ToA", correction_applied=False),
        selection=dict(start_s=config.start_s, end_s=config.end_s,
            energy_min_keV=config.energy_min_keV, energy_max_keV=config.energy_max_keV,
            time_rule="Inclusive aligned earliest-cluster ToA for BOTH populations",
            before_rule="All reconstructed clusters in the diagnostic time interval, including incomplete calibration",
            after_rule="Same time interval; finite summed energy, zero bad-energy pixels, inclusive energy limits",
            energy_timing_rule="Only fully calibrated multi-pixel clusters (threshold fallback counts as valid, as in the existing reconstruction)"),
        statistics=dict(histogram_step_ns=step, percentile_method="Inverse empirical CDF / nearest rank, using nearest-center histogram values",
            maximum_histogram_quantization_error_ns=step / 2,
            span_grid=dict(first_center_ns=0, step_ns=step, count=len(span_centers)),
            delay_grid=dict(first_center_ns=float(delay_centers[0]), step_ns=step, count=len(delay_centers)),
            pixel_energy_edges_keV=edges.tolist(), energy_bin_rule="[left, right), final right edge included",
            min_distinct_clusters_per_energy_bin=config.min_clusters_per_bin,
            reference_rule="Highest assigned/calibrated pixel energy; ties: earliest time, then smallest sorted-hit index",
            relative_delay_definition="Other pixel ToA minus highest-energy pixel ToA; positive means later",
            earliest_difference_definition="Earliest ToA minus highest-energy pixel ToA; nonpositive",
            energy_delay_weighting="One entry per nonreference pixel; independent cluster counts also reported",
            relationship_model="None; binned empirical statistics only, no interpolation or extrapolation",
            retained_histogram_bytes=sum(a.nbytes for a in state),
            reference_examples_note="First eligible clusters per worker section, capped at 128 total; illustrative, not a random sample. Every eligible cluster contributes to histograms."),
        populations=populations, reference_examples=accumulator.examples, warnings=warnings)


def export_photon_timing_report(output_path, data):
    report = photon_timing_report(data)
    temporary = str(output_path) + ".partial"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
    os.replace(temporary, output_path)
    return str(output_path)


def photon_timing_figure(data, population=0):
    """Standalone Figure, also usable with Agg for headless validation."""
    from matplotlib.colors import LogNorm
    if population not in (0, 1):
        raise ValueError("Population must be 0 (before) or 1 (after).")
    report = photon_timing_report(data)
    key = ("before_energy_selection", "after_energy_selection")[population]
    pop = report["populations"][key]
    config, state = data.photon_timing.config, data.photon_timing.state
    step = config.histogram_step_ns
    k = state[1].shape[-1] - 1
    dcenters = np.arange(-k, k + 1) * step
    dedges = np.arange(-k - 0.5, k + 1.5) * step
    scenters = np.arange(k + 1) * step
    edges = np.asarray(config.energy_edges_keV)
    fig = Figure(figsize=(13, 9), constrained_layout=True)
    axes = fig.subplots(3, 2).ravel()
    title = "Before energy selection" if population == 0 else "After energy selection"
    fig.suptitle(f"Photon Timing Diagnostics - {title}\n"
        f"t = {config.start_s:g} to {config.end_s:g} s; energy selection {config.energy_min_keV:g}-{config.energy_max_keV:g} keV; relative timing only")
    fractions = [pop["cluster_sizes"][s]["fraction"] for s in TIMING_SIZE_LABELS]
    axes[0].bar(("1", "2", "3", "4+"), [v or 0 for v in fractions])
    axes[0].set(xlabel="Cluster size (pixels)", ylabel="Fraction of reconstructed photons",
                title=f"Measured fractions (N = {pop['total_reconstructed_photons']:,})", ylim=(0, 1))
    for c, label in enumerate(("1 px", "2 px", "3 px", "4+ px")):
        h = state[1][population, c]
        if h.sum():
            axes[1].step(scenters, np.cumsum(h) / h.sum(), where="mid", label=label)
    axes[1].set(xlabel="Latest - earliest pixel ToA (ns)", ylabel="Cumulative fraction",
                title="Measured cluster-span CDFs (binned)", ylim=(0, 1.01))
    if axes[1].lines:
        axes[1].legend(fontsize=8)
    for g, label in enumerate(TIMING_GROUP_LABELS):
        ax = axes[2 + g]
        h = state[3][population, g]
        if h.sum():
            mesh = ax.pcolormesh(edges, dedges, np.ma.masked_equal(h.T, 0),
                                 norm=LogNorm(vmin=1, vmax=max(2, int(h.max()))), shading="flat")
            fig.colorbar(mesh, ax=ax, label="Measured pixel-pair count")
            occupied = np.flatnonzero(h.sum(axis=0))
            ax.set_ylim(dcenters[occupied[0]] - 3 * step, dcenters[occupied[-1]] + 3 * step)
        else:
            ax.text(.5, .5, "No eligible pixel pairs", ha="center", transform=ax.transAxes)
        ax.set(xlabel="Calibrated/assigned pixel energy (keV)",
               ylabel="Pixel ToA - highest-energy pixel ToA (ns)",
               title=f"Raw binned measurements: {label.replace('_', ' ')}")
        rows = pop["energy_timing"][label]["energy_bins"]
        med = np.asarray([r["delay_percentiles_ns"]["50"] if r["sufficient_statistics"] else np.nan for r in rows])
        low = np.asarray([r["delay_percentiles_ns"]["5"] if r["sufficient_statistics"] else np.nan for r in rows])
        high = np.asarray([r["delay_percentiles_ns"]["95"] if r["sufficient_statistics"] else np.nan for r in rows])
        color = ("#1f77b4", "#d95f02")[g]
        centers = (edges[:-1] + edges[1:]) / 2
        axes[4].plot(centers, med, "o", ms=3, color=color, label=label.replace('_', ' '))
        # Piecewise-constant bands; never connect bins across missing statistics.
        for b in range(len(rows)):
            if np.isfinite(med[b]):
                axes[4].fill_between(edges[b:b + 2], low[b], high[b], color=color, alpha=.2)
        hfirst = state[2][population, g]
        if hfirst.sum():
            axes[5].step(dcenters, hfirst / hfirst.sum(), where="mid", color=color,
                         label=label.replace('_', ' '))
    axes[4].set(xlabel="Calibrated/assigned pixel energy (keV)", ylabel="Relative delay (ns)",
        title=f"Estimated bin medians + 5-95% spread (>= {config.min_clusters_per_bin} clusters/bin)")
    axes[4].legend(fontsize=8)
    axes[5].set(xlabel="Earliest ToA - highest-energy pixel ToA (ns)", ylabel="Fraction per timing bin",
                title="Measured timestamp-choice differences", xlim=(-k * step - step, step))
    if axes[5].lines:
        axes[5].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=.2)
    return fig


@njit(cache=True, nogil=True)
def _cluster_calibrated(
    time_array,
    tot_array,
    x_all,
    y_all,
    energy_all,
    chip_all,
    valid_geometry,
    valid_energy,
    time_window_s,
    maximum_span_s,
    output_x,
    output_y,
    output_time,
    output_energy,
    output_tot,
    output_size,
    output_bad_energy,
    output_span_ns,
    output_chip,
    timing_state=None,
    timing_edges=None,
    timing_parameters=None,
):
    event_count = len(tot_array)
    assigned = np.zeros(event_count, dtype=np.bool_)
    cluster_queue = np.empty(event_count, dtype=np.int64)
    cluster_count = 0
    span_rejected_links = 0

    for seed_index in range(event_count):
        if not valid_geometry[seed_index] or assigned[seed_index]:
            continue

        assigned[seed_index] = True
        cluster_queue[0] = seed_index
        queue_head = 0
        queue_tail = 1
        cluster_energy = 0.0
        cluster_tot = 0.0
        cluster_min_time = time_array[seed_index]
        cluster_max_time = time_array[seed_index]
        bad_energy_count = 0
        maximum_energy = -1.0
        representative_x = x_all[seed_index]
        representative_y = y_all[seed_index]
        representative_chip = chip_all[seed_index]

        while queue_head < queue_tail:
            current_index = cluster_queue[queue_head]
            queue_head += 1
            current_time = time_array[current_index]

            if valid_energy[current_index]:
                current_energy = energy_all[current_index]
                cluster_energy += current_energy
                if current_energy > maximum_energy:
                    maximum_energy = current_energy
                    representative_x = x_all[current_index]
                    representative_y = y_all[current_index]
                    representative_chip = chip_all[current_index]
            else:
                bad_energy_count += 1
            cluster_tot += tot_array[current_index]

            neighbor_index = current_index - 1
            while (
                neighbor_index >= 0
                and current_time - time_array[neighbor_index] <= time_window_s
            ):
                if (
                    not assigned[neighbor_index]
                    and valid_geometry[neighbor_index]
                    and chip_all[current_index] == chip_all[neighbor_index]
                ):
                    dx = abs(x_all[current_index] - x_all[neighbor_index])
                    dy = abs(y_all[current_index] - y_all[neighbor_index])
                    if dx <= 1.0 and dy <= 1.0 and not (dx == 0.0 and dy == 0.0):
                        candidate_min = min(cluster_min_time, time_array[neighbor_index])
                        candidate_max = max(cluster_max_time, time_array[neighbor_index])
                        if candidate_max - candidate_min <= maximum_span_s:
                            assigned[neighbor_index] = True
                            cluster_queue[queue_tail] = neighbor_index
                            queue_tail += 1
                            cluster_min_time = candidate_min
                            cluster_max_time = candidate_max
                        else:
                            span_rejected_links += 1
                neighbor_index -= 1

            neighbor_index = current_index + 1
            while (
                neighbor_index < event_count
                and time_array[neighbor_index] - current_time <= time_window_s
            ):
                if (
                    not assigned[neighbor_index]
                    and valid_geometry[neighbor_index]
                    and chip_all[current_index] == chip_all[neighbor_index]
                ):
                    dx = abs(x_all[current_index] - x_all[neighbor_index])
                    dy = abs(y_all[current_index] - y_all[neighbor_index])
                    if dx <= 1.0 and dy <= 1.0 and not (dx == 0.0 and dy == 0.0):
                        candidate_min = min(cluster_min_time, time_array[neighbor_index])
                        candidate_max = max(cluster_max_time, time_array[neighbor_index])
                        if candidate_max - candidate_min <= maximum_span_s:
                            assigned[neighbor_index] = True
                            cluster_queue[queue_tail] = neighbor_index
                            queue_tail += 1
                            cluster_min_time = candidate_min
                            cluster_max_time = candidate_max
                        else:
                            span_rejected_links += 1
                neighbor_index += 1

        valid_energy_pixels = queue_tail - bad_energy_count
        output_energy[cluster_count] = (
            np.nan if valid_energy_pixels == 0 else cluster_energy
        )
        output_x[cluster_count] = representative_x
        output_y[cluster_count] = representative_y
        output_chip[cluster_count] = representative_chip
        output_tot[cluster_count] = cluster_tot
        output_time[cluster_count] = cluster_min_time
        output_size[cluster_count] = queue_tail
        output_bad_energy[cluster_count] = bad_energy_count
        output_span_ns[cluster_count] = (
            cluster_max_time - cluster_min_time
        ) * 1e9
        if timing_state is not None:
            _observe_photon_timing(
                timing_state, timing_edges, timing_parameters, cluster_queue,
                queue_tail, time_array, energy_all, chip_all, cluster_min_time,
                cluster_max_time, output_energy[cluster_count], bad_energy_count,
                cluster_count,
            )
        cluster_count += 1

    return cluster_count, span_rejected_links


@njit(cache=True)
def _cluster_boundaries(times, time_window_s, workers):
    """Choose coarse slices separated by gaps that no cluster link can cross."""
    count = len(times)
    target = max(100_000, (count + workers - 1) // workers)
    boundaries = [0]
    stop = target
    while stop < count:
        if times[stop] - times[stop - 1] > time_window_s:
            boundaries.append(stop)
            stop += target
        else:
            stop += 1
    boundaries.append(count)
    return boundaries


def cluster_charge_sharing(
    time_array,
    tot_array,
    matrix_idx_array,
    calibration_a,
    calibration_b,
    calibration_c,
    calibration_t,
    time_window_s,
    maximum_span_s,
    cpu_workers=None,
    fallback_threshold_keV=0.0,
    photon_timing=None,
    diagnostic_offset_s=0.0,
    diagnostic_acquisition_index=0,
):
    """Reconstruct adjacent same-chip clusters and measure the neighbor delta-t histogram."""
    workers = (
        min(default_cpu_workers(), get_num_threads())
        if cpu_workers is None
        else cpu_workers
    )
    if workers < 1:
        raise ValueError("CPU workers must be at least one.")
    previous_threads = get_num_threads()
    set_num_threads(min(workers, previous_threads))
    try:
        calibrated = _calibrate_pixels(
            tot_array,
            matrix_idx_array,
            calibration_a,
            calibration_b,
            calibration_c,
            calibration_t,
            float(fallback_threshold_keV),
        )
    finally:
        set_num_threads(previous_threads)

    x_all, y_all, energy_all, chip_all, valid_geometry, valid_energy = calibrated
    dt_counts, dt_fine_counts = _compute_neighbor_dt_histogram(
        time_array, x_all, y_all, chip_all, valid_geometry
    )

    count = len(tot_array)
    output = tuple(
        np.empty(count, dtype=dtype)
        for dtype in (
            np.float64,
            np.float64,
            np.float64,
            np.float64,
            np.float64,
            np.int32,
            np.int32,
            np.float64,
            np.int16,
        )
    )
    boundaries = _cluster_boundaries(time_array, time_window_s, workers)
    sections = list(zip(boundaries, boundaries[1:]))

    diagnostic_states = None
    if photon_timing is not None:
        config = photon_timing.config
        # Bound extra diagnostic memory even for unusually fine bins/many workers.
        per_state = sum(a.nbytes for a in photon_timing.state)
        if per_state * (len(sections) + 1) > 256 * 1024**2:
            raise ValueError("Timing diagnostics would exceed 256 MiB of histograms. "
                             "Use fewer/coarser energy or timing bins, or fewer CPU workers.")
        if not np.isclose(photon_timing.maximum_span_ns, maximum_span_s * 1e9, rtol=1e-12, atol=0):
            raise ValueError("Diagnostic maximum span must match the reconstruction maximum span.")
        diagnostic_states = [_new_timing_state(config, photon_timing.maximum_span_ns)
                             for _ in sections]
        timing_edges = np.asarray(config.energy_edges_keV, dtype=np.float64)
        timing_parameters = np.asarray((config.start_s, config.end_s,
            config.energy_min_keV, config.energy_max_keV, config.histogram_step_ns,
            diagnostic_offset_s, fallback_threshold_keV), dtype=np.float64)

    def reconstruct(section):
        span = slice(*section)
        optional = () if diagnostic_states is None else (
            diagnostic_states[section_indices[section]], timing_edges, timing_parameters)
        return _cluster_calibrated(
            time_array[span],
            tot_array[span],
            *(column[span] for column in calibrated),
            time_window_s,
            maximum_span_s,
            *(column[span] for column in output),
            *optional,
        )

    section_indices = {section: i for i, section in enumerate(sections)}
    if len(sections) == 1:
        result = [reconstruct(sections[0])]
    else:
        with ThreadPoolExecutor(max_workers=len(sections)) as pool:
            result = list(pool.map(reconstruct, sections))

    if diagnostic_states is not None:
        before_counts = photon_timing.state[0].sum(axis=1).copy()
        for state in diagnostic_states:
            photon_timing.merge_section(state, diagnostic_acquisition_index, diagnostic_offset_s)
        photon_timing.acquisitions.append(
            (photon_timing.state[0].sum(axis=1) - before_counts).tolist())
    written = rejected = 0
    for (start, _), (clusters, span_rejections) in zip(sections, result):
        if written != start:
            for column in output:
                column[written : written + clusters] = column[start : start + clusters]
        written += clusters
        rejected += span_rejections
    return (*(column[:written] for column in output), rejected, dt_counts, dt_fine_counts)


@dataclass
class ProcessedData:
    x: np.ndarray
    y: np.ndarray
    toa_s: np.ndarray
    energy_keV: np.ndarray
    tot_sum: np.ndarray
    cluster_size: np.ndarray
    bad_energy_pixels: np.ndarray
    cluster_span_ns: np.ndarray
    chip_id: np.ndarray
    px5_toa_s: np.ndarray
    source_folder: str
    t3p_files: list[str]
    h5_files: list[str]
    raw_counts_by_file: np.ndarray
    file_sizes_bytes: np.ndarray
    heartbeat_records_by_file: np.ndarray
    heartbeat_anchors_by_file: np.ndarray
    h5_durations_s: np.ndarray
    raw_pixel_events: int
    rejected_geometry_records: int
    span_rejected_links: int
    charge_window_ns: float
    maximum_span_ns: float
    calibration_file: str
    calibration_sha256: str
    t3p_seconds: float = 0.0
    reconstruction_seconds: float = 0.0
    cpu_workers: int = 1
    acquisition_index: np.ndarray | None = None
    acquisition_metadata: list = field(default_factory=list)
    timeline_mode: str = "contiguous"
    skirt_threshold_fallback_applied: bool = True
    neighbor_dt_edges_ns: np.ndarray = field(
        default_factory=lambda: np.linspace(0.0, NEIGHBOR_DT_MAX_NS, NEIGHBOR_DT_BINS + 1)
    )
    neighbor_dt_counts: np.ndarray = field(
        default_factory=lambda: np.zeros(NEIGHBOR_DT_BINS, dtype=np.int64)
    )
    neighbor_dt_fine_counts: np.ndarray = field(
        default_factory=lambda: np.zeros(NEIGHBOR_DT_FINE_BINS, dtype=np.int64)
    )
    recommended_charge_window_ns: float = 150.0
    active_window_starts_s: np.ndarray = field(
        default_factory=lambda: np.array([], dtype=np.float64)
    )
    active_window_ends_s: np.ndarray = field(
        default_factory=lambda: np.array([], dtype=np.float64)
    )
    photon_timing: PhotonTimingAccumulator | None = None


def acquisition_file_key(path):
    name = Path(path).name
    match = re.search(r"(?i)^(.*?)[_-]r(\d+)(.*)\.t3p$", name)
    return (
        (
            natural_sort_key(match.group(1)),
            int(match.group(2)),
            natural_sort_key(match.group(3)),
        )
        if match
        else (natural_sort_key(name), -1, [])
    )


def selected_acquisitions(folder, selected_files=None, timeline_mode="contiguous"):
    if timeline_mode not in ("contiguous", "wall_clock"):
        raise ValueError("timeline_mode must be 'contiguous' or 'wall_clock'")
    paths = (
        [
            p
            for p in Path(folder).iterdir()
            if p.is_file() and p.suffix.lower() == ".t3p"
        ]
        if selected_files is None
        else [Path(p) for p in selected_files]
    )
    paths = sorted(set(p.resolve() for p in paths), key=acquisition_file_key)
    if not paths:
        raise ValueError("Select at least one .t3p file.")
    if any(not p.is_file() or p.suffix.lower() != ".t3p" for p in paths):
        raise ValueError("The selection contains a missing or non-T3P file.")
    if len({p.parent for p in paths}) != 1:
        raise ValueError("Select acquisitions from the same dataset folder.")

    rows = []
    for path in paths:
        info = Path(str(path) + ".info")
        fields = {}
        if info.exists():
            lines = info.read_text(encoding="utf-8-sig").splitlines()
            for i, line in enumerate(lines):
                match = re.match(r'^"([^"\r\n]+)"\s*\(', line.strip())
                if match and i + 2 < len(lines):
                    fields[match.group(1)] = lines[i + 2].strip()

        def decimal_field(key):
            if key not in fields:
                return None
            try:
                value = Decimal(fields[key])
            except InvalidOperation as exc:
                raise ValueError(f"{info.name}: invalid {key}") from exc
            if not value.is_finite():
                raise ValueError(f"{info.name}: nonfinite {key}")
            return value

        start = decimal_field("Start time")
        duration = decimal_field("Acq time")
        threshold = decimal_field("Threshold")
        if duration is not None and duration <= 0:
            raise ValueError(f"{info.name}: acquisition duration must be positive.")
        if len(paths) > 1 and (start is None or duration is None):
            raise ValueError(
                f"{info.name}: Start time and Acq time are required to combine acquisitions."
            )
        rows.append(
            dict(
                path=str(path),
                info_file=str(info),
                start=start,
                duration=duration,
                threshold_keV=float(threshold) if threshold is not None else 5.0,
                fields=fields,
            )
        )

    boards = {r["fields"].get("ChipboardID") for r in rows} - {None}
    if len(boards) > 1:
        raise ValueError("Selected metadata refer to different detector boards.")
    for previous, current in zip(rows, rows[1:]):
        delta = current["start"] - previous["start"]
        if delta <= 0:
            raise ValueError(
                "Acquisition starts do not increase in r-number order. "
                "Continuous file fragments need a different mode; no reset was guessed."
            )
        if delta < previous["duration"]:
            raise ValueError(
                "Acquisition metadata overlap: "
                + Path(previous["path"]).name
                + " and "
                + Path(current["path"]).name
                + ". An interrupted acquisition or incorrect metadata needs inspection."
            )

    origin = rows[0]["start"]
    cumulative_duration = Decimal("0")
    for row in rows:
        wall_offset = float(row["start"] - origin) if origin is not None else 0.0
        contig_offset = float(cumulative_duration)
        row["wall_clock_offset_s"] = wall_offset
        row["contiguous_offset_s"] = contig_offset
        row["offset_s"] = (
            contig_offset if timeline_mode == "contiguous" else wall_offset
        )
        if row["duration"] is not None:
            cumulative_duration += row["duration"]
    return rows


def load_advacam_t3p(filepath, duration_s=None, clip_to_duration=False):
    """Parse one restarted acquisition and unwrap its 28-bit ToA per chip."""
    dtype = np.dtype(
        [
            ("matrixIdx", "<u4"),
            ("toa", "<u8"),
            ("overflow", "u1"),
            ("ftoa", "u1"),
            ("tot", "<u2"),
        ]
    )
    before = os.stat(filepath)
    if before.st_size % 16:
        raise ValueError(
            f"{Path(filepath).name}: incomplete binary record or embedded text. "
            "This mode requires trigger-free 16-byte records."
        )
    records = np.fromfile(filepath, dtype=dtype)
    after = os.stat(filepath)
    if before.st_size != after.st_size or before.st_mtime_ns != after.st_mtime_ns:
        raise ValueError(
            "Acquisition file changed during reading. Wait until acquisition finishes."
        )
    if len(records) * 16 != before.st_size:
        raise ValueError("Could not read the complete acquisition file.")
    if np.any(records["matrixIdx"] >= 131072):
        raise ValueError(
            "Unexpected pixel index, trigger record, or corrupt binary layout; no records discarded."
        )
    if np.any(records["toa"] >= (1 << 28)) or np.any(records["ftoa"] > 31):
        raise ValueError(
            "Unexpected ToA/FToA field: this mode is for the verified 28-bit AdvaPIX data."
        )
    ids = records["matrixIdx"].astype(np.uint32)
    chips = ids // 65536
    if np.any(records["overflow"] != chips) or np.any(records["tot"] > 1023):
        raise ValueError(
            "Unexpected flag/ToT field or special record; inspect this acquisition before processing."
        )

    times = np.empty(len(records), dtype=np.float64)
    diagnostics = dict(
        file_size_bytes=before.st_size,
        valid_pixel_records=len(records),
        clipped_tail_records=0,
        rejected_geometry_records=0,
        heartbeat_records=0,
        heartbeat_anchors=0,
        chips={},
        warnings=[],
    )

    expected_cycles = (
        int((duration_s * TICK_RATE_HZ) // ROLLOVER_PERIOD_TICKS)
        if duration_s is not None
        else None
    )

    for chip in np.unique(chips):
        mask = chips == chip
        raw = records["toa"][mask].astype(np.float64)
        unwrapped, _, cycles = _unwrap_28bit_ticks(raw)
        times[mask] = (unwrapped - records["ftoa"][mask] / 16.0) / TICK_RATE_HZ
        delta = np.diff(raw)
        forward_wraps = int(np.sum(delta < -(1 << 27)))
        backward_wraps = int(np.sum(delta > (1 << 27)))
        net_wraps = forward_wraps - backward_wraps
        largest_step_s = (
            float(np.max(np.abs(np.diff(unwrapped))) / TICK_RATE_HZ)
            if len(raw) > 1
            else 0.0
        )
        diag = dict(
            records=int(mask.sum()),
            first_raw_tick=int(raw[0]),
            final_cycles=int(cycles),
            expected_cycles=expected_cycles,
            forward_wraps=forward_wraps,
            backward_wraps=backward_wraps,
            readout_reorders_at_rollover=backward_wraps,
            largest_unwrapped_step_s=largest_step_s,
        )
        diagnostics["chips"][str(int(chip))] = diag
        if raw[0] / TICK_RATE_HZ > 0.5 or largest_step_s > 0.5:
            diagnostics["warnings"].append(
                f"Chip {chip}: sparse timing interval (> 0.5 s); rollover count needs review."
            )
        if expected_cycles is not None and abs(int(cycles) - expected_cycles) > 1:
            diagnostics["warnings"].append(
                f"Chip {chip}: final rollover cycle count ({cycles}) differs from expected ({expected_cycles})."
            )
        elif net_wraps < 0:
            diagnostics["warnings"].append(
                f"Chip {chip}: net negative rollover count ({net_wraps}); inspect ordering."
            )

    if len(times):
        if times.min() < -50e-9:
            raise ValueError(
                "Reconstructed time predates acquisition start; counter ambiguity detected."
            )
        if duration_s is not None:
            if times.max() > duration_s + 0.005:
                raise ValueError(
                    "Reconstructed time exceeds the configured acquisition duration."
                )
            if times.max() < duration_s - max(1.0, duration_s * 0.01):
                diagnostics["warnings"].append(
                    "Recorded span is shorter than configured duration; exposure is unverified."
                )
    else:
        diagnostics["warnings"].append(
            "Acquisition contains no pixel records; exposure is unverified."
        )

    order = np.argsort(times, kind="mergesort")
    times = times[order]
    tots = records["tot"][order].astype(np.float64)
    ids = ids[order]

    # In contiguous stitching mode, clamp each acquisition strictly to [0, duration_s)
    # so consecutive 300.0 s blocks never overlap due to sub-millisecond gate closure tails.
    if clip_to_duration and duration_s is not None and len(times):
        in_window = (times >= 0.0) & (times < duration_s)
        clipped = int(len(times) - np.count_nonzero(in_window))
        diagnostics["clipped_tail_records"] = clipped
        if clipped > 0:
            times = times[in_window]
            tots = tots[in_window]
            ids = ids[in_window]

    diagnostics["timing_status"] = (
        "requires_review" if diagnostics["warnings"] else "consistency_checks_passed"
    )
    diagnostics["limitation"] = (
        "Modulo counters alone cannot exclude missed full cycles during silent intervals."
    )
    return times, tots, ids, diagnostics


def process_dataset(
    folder,
    calibration_file,
    charge_window_ns,
    maximum_span_ns,
    progress_callback=None,
    cpu_workers=None,
    selected_files=None,
    timeline_mode="contiguous",
    use_threshold_fallback=True,
    photon_timing_config=None,
):
    if (
        not np.isfinite(charge_window_ns)
        or charge_window_ns <= 0
        or maximum_span_ns < charge_window_ns
    ):
        raise ValueError(
            "Use a positive charge window and a maximum span at least as large."
        )
    if not np.isfinite(maximum_span_ns):
        raise ValueError("Maximum cluster span must be finite.")
    cpu_workers = (
        min(default_cpu_workers(), get_num_threads())
        if cpu_workers is None
        else cpu_workers
    )
    if cpu_workers < 1:
        raise ValueError("CPU workers must be at least one.")
    photon_timing = (PhotonTimingAccumulator(photon_timing_config, maximum_span_ns)
                     if photon_timing_config is not None else None)
    progress = progress_callback or (lambda message: None)
    acquisitions = selected_acquisitions(
        folder, selected_files, timeline_mode=timeline_mode
    )
    progress("Loading detector calibration...")
    calibration = load_calibration_matrices(calibration_file)
    columns = [[] for _ in range(9)]
    acquisition_ids, provenance = [], []
    active_starts, active_ends = [], []
    total_dt_counts = np.zeros(NEIGHBOR_DT_BINS, dtype=np.int64)
    total_dt_fine_counts = np.zeros(NEIGHBOR_DT_FINE_BINS, dtype=np.int64)
    parse_seconds = reconstruction_seconds = 0.0
    span_rejections = 0
    previous_event_end = None
    clip_to_duration = timeline_mode == "contiguous"

    for i, acquisition in enumerate(acquisitions):
        path = acquisition["path"]
        progress(
            f"Parsing selected acquisition {i + 1}/{len(acquisitions)}: {Path(path).name}"
        )
        started = time.perf_counter()
        duration = (
            float(acquisition["duration"])
            if acquisition["duration"] is not None
            else None
        )
        raw_time, raw_tot, raw_matrix, diagnostics = load_advacam_t3p(
            path, duration, clip_to_duration=clip_to_duration
        )
        parse_seconds += time.perf_counter() - started
        offset = acquisition["offset_s"]
        if (
            len(raw_time)
            and previous_event_end is not None
            and offset + raw_time[0] < previous_event_end
        ):
            raise ValueError("Acquisition event windows overlap after alignment.")
        if len(raw_time):
            previous_event_end = offset + raw_time[-1]

        active_starts.append(offset)
        active_ends.append(
            offset + duration
            if duration is not None
            else (offset + raw_time[-1] if len(raw_time) else offset)
        )

        for warning in diagnostics["warnings"]:
            progress(f"TIMING REVIEW ({Path(path).name}): {warning}")
        progress(
            f"Calibrating and clustering {len(raw_time):,} pixels in {Path(path).name}..."
        )
        started = time.perf_counter()
        fallback_keV = (
            acquisition["threshold_keV"] if use_threshold_fallback else 0.0
        )
        result = cluster_charge_sharing(
            raw_time,
            raw_tot,
            raw_matrix,
            *calibration,
            charge_window_ns * 1e-9,
            maximum_span_ns * 1e-9,
            cpu_workers=cpu_workers,
            fallback_threshold_keV=fallback_keV,
            photon_timing=photon_timing,
            diagnostic_offset_s=offset,
            diagnostic_acquisition_index=i,
        )
        reconstruction_seconds += time.perf_counter() - started
        del raw_time, raw_tot, raw_matrix
        result = list(result)
        # Cluster on local detector time; never merge pixels from separate acquisitions.
        result[2] = result[2] + offset
        for parts, array in zip(columns, result[:9]):
            parts.append(array)
        acquisition_ids.append(np.full(len(result[2]), i, dtype=np.uint32))
        span_rejections += int(result[9])
        total_dt_counts += result[10]
        total_dt_fine_counts += result[11]
        provenance.append(
            dict(
                filename=Path(path).name,
                info_file=acquisition["info_file"],
                start_time=(
                    str(acquisition["start"])
                    if acquisition["start"] is not None
                    else None
                ),
                offset_s=offset,
                contiguous_offset_s=acquisition["contiguous_offset_s"],
                wall_clock_offset_s=acquisition["wall_clock_offset_s"],
                configured_duration_s=duration,
                threshold_keV=acquisition["threshold_keV"],
                metadata=acquisition["fields"],
                diagnostics=diagnostics,
            )
        )

    arrays = [np.concatenate(parts) for parts in columns]
    acquisition_index = np.concatenate(acquisition_ids)
    if len(arrays[2]) > 1 and np.any(np.diff(arrays[2]) < 0):
        order = np.argsort(arrays[2], kind="mergesort")
        arrays = [array[order] for array in arrays]
        acquisition_index = acquisition_index[order]
    x, y, toa, energy, tot, sizes, bad, spans, chips = arrays

    dt_edges_ns = np.linspace(0.0, NEIGHBOR_DT_MAX_NS, NEIGHBOR_DT_BINS + 1)
    recommended_window_ns = estimate_recommended_charge_window_ns(
        dt_edges_ns, total_dt_counts, default_ns=150.0
    )

    progress(
        f"Complete: {len(toa):,} photons from {len(acquisitions)} selected acquisitions."
    )
    return ProcessedData(
        x=x,
        y=y,
        toa_s=toa,
        energy_keV=energy,
        tot_sum=tot,
        cluster_size=sizes,
        bad_energy_pixels=bad,
        cluster_span_ns=spans,
        chip_id=chips,
        px5_toa_s=np.array([], dtype=np.float64),
        source_folder=str(Path(acquisitions[0]["path"]).parent),
        t3p_files=[a["path"] for a in acquisitions],
        h5_files=[],
        raw_counts_by_file=np.asarray(
            [a["diagnostics"]["valid_pixel_records"] for a in provenance],
            dtype=np.int64,
        ),
        file_sizes_bytes=np.asarray(
            [a["diagnostics"]["file_size_bytes"] for a in provenance],
            dtype=np.int64,
        ),
        heartbeat_records_by_file=np.zeros(len(acquisitions), dtype=np.int64),
        heartbeat_anchors_by_file=np.zeros(len(acquisitions), dtype=np.int64),
        h5_durations_s=np.array([], dtype=np.float64),
        raw_pixel_events=sum(
            a["diagnostics"]["valid_pixel_records"] for a in provenance
        ),
        rejected_geometry_records=0,
        span_rejected_links=span_rejections,
        charge_window_ns=charge_window_ns,
        maximum_span_ns=maximum_span_ns,
        calibration_file=os.path.abspath(calibration_file),
        calibration_sha256=sha256_file(calibration_file),
        t3p_seconds=parse_seconds,
        reconstruction_seconds=reconstruction_seconds,
        cpu_workers=cpu_workers,
        acquisition_index=acquisition_index,
        acquisition_metadata=provenance,
        timeline_mode=timeline_mode,
        skirt_threshold_fallback_applied=bool(use_threshold_fallback),
        neighbor_dt_edges_ns=dt_edges_ns,
        neighbor_dt_counts=total_dt_counts,
        neighbor_dt_fine_counts=total_dt_fine_counts,
        recommended_charge_window_ns=recommended_window_ns,
        active_window_starts_s=np.asarray(active_starts, dtype=np.float64),
        active_window_ends_s=np.asarray(active_ends, dtype=np.float64),
        photon_timing=photon_timing,
    )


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


def _create_slice_dataset(
    group,
    name,
    source,
    first,
    last,
    dtype,
    units,
    description,
    progress_callback=None,
    selection_mask=None,
):
    """Write a time slice in bounded chunks, optionally selecting photon rows."""
    source_count = max(0, last - first)
    if selection_mask is None:
        count = source_count
    else:
        selection_mask = np.asarray(selection_mask)
        if selection_mask.dtype != np.bool_ or selection_mask.shape != (source_count,):
            raise ValueError(
                "Selection mask must be boolean and match the source slice"
            )
        count = int(np.count_nonzero(selection_mask))
    if count == 0:
        dataset = group.create_dataset(name, shape=(0,), dtype=dtype)
    else:
        chunk_length = min(1_000_000, count)
        dataset = group.create_dataset(
            name,
            shape=(count,),
            dtype=dtype,
            chunks=(chunk_length,),
            compression="lzf",
            shuffle=True,
        )
        output_start = 0
        for slice_start in range(0, source_count, 1_000_000):
            slice_stop = min(source_count, slice_start + 1_000_000)
            values = source[first + slice_start : first + slice_stop]
            if selection_mask is not None:
                values = values[selection_mask[slice_start:slice_stop]]
            output_stop = output_start + len(values)
            if output_stop > output_start:
                dataset[output_start:output_stop] = values
            output_start = output_stop
            if progress_callback is not None:
                progress_callback(name, slice_stop / source_count)
    dataset.attrs["units"] = units
    dataset.attrs["description"] = description
    return dataset


def export_processed_hdf5(
    output_path: str,
    data: ProcessedData,
    dataset_label: str,
    start_s: float,
    end_s: float,
    timeline_bin_s: float,
    energy_min_keV: float,
    energy_max_keV: float,
    energy_bin_width_keV: float = 1.0 / 3.0,
    neighbor_dt_bin_width_ns: float = 2.0,
    progress_callback=None,
):
    started = time.perf_counter()
    qc = compute_qc(
        data,
        start_s,
        end_s,
        timeline_bin_s,
        energy_min_keV,
        energy_max_keV,
        energy_bin_width_keV=energy_bin_width_keV,
        neighbor_dt_bin_width_ns=neighbor_dt_bin_width_ns,
    )
    first, last = qc["first"], qc["last"]
    selection_mask = qc["selection_mask"]
    exported_photons = qc["selected_photons"]
    px5_first = int(np.searchsorted(data.px5_toa_s, start_s, side="left"))
    px5_last = int(np.searchsorted(data.px5_toa_s, end_s, side="right"))
    temporary_path = output_path + ".partial"

    if os.path.exists(temporary_path):
        os.remove(temporary_path)

    def field_progress(field, fraction):
        if progress_callback is not None:
            progress_callback(f"Writing {field}: {fraction:.0%}")

    with h5py.File(temporary_path, "w") as handle:
        handle.attrs["format_name"] = FORMAT_NAME
        handle.attrs["format_version"] = FORMAT_VERSION
        handle.attrs["preprocessor_name"] = APP_NAME
        handle.attrs["preprocessor_version"] = APP_VERSION
        handle.attrs["created_utc"] = datetime.now(timezone.utc).isoformat()
        handle.attrs["dataset_label"] = dataset_label
        handle.attrs["source_folder"] = data.source_folder
        handle.attrs["calibration_file"] = data.calibration_file
        handle.attrs["calibration_sha256"] = data.calibration_sha256
        handle.attrs["charge_sharing_window_ns"] = data.charge_window_ns
        handle.attrs["maximum_cluster_span_ns"] = data.maximum_span_ns
        handle.attrs["recommended_charge_sharing_window_ns"] = (
            data.recommended_charge_window_ns
        )
        handle.attrs["skirt_threshold_fallback_applied"] = (
            data.skirt_threshold_fallback_applied
        )
        handle.attrs["timeline_alignment_mode"] = data.timeline_mode
        handle.attrs["export_time_start_s"] = start_s
        handle.attrs["export_time_end_s"] = end_s
        handle.attrs["energy_filter_applied"] = True
        handle.attrs["export_energy_min_keV"] = energy_min_keV
        handle.attrs["export_energy_max_keV"] = energy_max_keV
        handle.attrs["export_energy_bounds_inclusive"] = True
        handle.attrs["require_fully_calibrated_clusters"] = True
        handle.attrs["raw_pixel_events"] = data.raw_pixel_events
        handle.attrs["reconstructed_photons_before_time_cut"] = len(data.toa_s)
        handle.attrs["reconstructed_photons_in_time_window"] = qc["time_window_photons"]
        handle.attrs["excluded_invalid_energy_photons"] = qc["invalid_energy_photons"]
        handle.attrs["excluded_out_of_range_photons"] = qc["out_of_range_photons"]
        handle.attrs["exported_photons"] = exported_photons
        handle.attrs["exported_px5_events"] = px5_last - px5_first
        if len(data.toa_s):
            handle.attrs["reconstructed_toa_min_s"] = float(data.toa_s[0])
            handle.attrs["reconstructed_toa_max_s"] = float(data.toa_s[-1])
            handle.attrs["reconstructed_duration_s"] = float(
                data.toa_s[-1] - data.toa_s[0]
            )
        handle.attrs["rejected_geometry_records"] = data.rejected_geometry_records
        handle.attrs["span_rejected_neighbor_links"] = data.span_rejected_links
        if data.timeline_mode == "contiguous":
            handle.attrs["toa_reference"] = (
                "Contiguous active exposure time in seconds (0..sum(Acq time)). "
                "Local 28-bit ToA/FToA is unwrapped separately per acquisition; "
                "file k is offset by the exact sum of preceding configured durations so "
                "inter-file dead gaps are removed. Cluster ToA is earliest pixel ToA."
            )
        else:
            handle.attrs["toa_reference"] = (
                "Seconds since first selected acquisition start. Local 28-bit ToA/FToA "
                "is unwrapped separately per acquisition; offsets use .info Start time. "
                "Cluster ToA is the earliest constituent-pixel ToA."
            )
        handle.attrs["coordinate_convention"] = (
            "Global detector coordinates: x=0..511, y=0..255. "
            "Cluster position is the valid-energy pixel with maximum energy."
        )
        handle.attrs["energy_definition"] = (
            "Sum of individually calibrated constituent-pixel energies."
        )
        handle.attrs["permanent_filters"] = (
            "Timepix3 photons: inclusive ToA interval and inclusive summed-cluster "
            "energy interval; finite energy and bad_energy_pixels == 0 required. "
            "PX5: ToA interval only."
        )

        photons = handle.create_group("photons")
        _create_slice_dataset(
            photons,
            "x",
            data.x,
            first,
            last,
            np.uint16,
            "pixel",
            "Global x coordinate of representative cluster pixel",
            field_progress,
            selection_mask=selection_mask,
        )
        _create_slice_dataset(
            photons,
            "y",
            data.y,
            first,
            last,
            np.uint16,
            "pixel",
            "Global y coordinate of representative cluster pixel",
            field_progress,
            selection_mask=selection_mask,
        )
        _create_slice_dataset(
            photons,
            "toa_s",
            data.toa_s,
            first,
            last,
            np.float64,
            "s",
            "Aligned cluster Time of Arrival",
            field_progress,
            selection_mask=selection_mask,
        )
        _create_slice_dataset(
            photons,
            "energy_keV",
            data.energy_keV,
            first,
            last,
            np.float64,
            "keV",
            "Sum of all calibrated constituent-pixel energies within export limits",
            field_progress,
            selection_mask=selection_mask,
        )
        _create_slice_dataset(
            photons,
            "tot_sum",
            data.tot_sum,
            first,
            last,
            np.uint32,
            "clock ticks",
            "Sum of raw constituent-pixel ToT values",
            field_progress,
            selection_mask=selection_mask,
        )
        _create_slice_dataset(
            photons,
            "cluster_size",
            data.cluster_size,
            first,
            last,
            np.uint16,
            "pixels",
            "Number of pixels merged into the photon cluster",
            field_progress,
            selection_mask=selection_mask,
        )
        _create_slice_dataset(
            photons,
            "cluster_span_ns",
            data.cluster_span_ns,
            first,
            last,
            np.float32,
            "ns",
            "Latest minus earliest constituent-pixel ToA",
            field_progress,
            selection_mask=selection_mask,
        )
        _create_slice_dataset(
            photons,
            "bad_energy_pixels",
            data.bad_energy_pixels,
            first,
            last,
            np.uint16,
            "pixels",
            "Constituent pixels for which energy calibration failed",
            field_progress,
            selection_mask=selection_mask,
        )
        _create_slice_dataset(
            photons,
            "chip_id",
            data.chip_id,
            first,
            last,
            np.uint8,
            "index",
            "Timepix3 chip containing the representative cluster pixel",
            field_progress,
            selection_mask=selection_mask,
        )

        if data.acquisition_index is not None:
            _create_slice_dataset(
                photons,
                "acquisition_index",
                data.acquisition_index,
                first,
                last,
                np.uint32,
                "index",
                "Index into provenance/t3p_files (selected acquisitions)",
                field_progress,
                selection_mask=selection_mask,
            )

        px5 = handle.create_group("px5")
        _create_slice_dataset(
            px5,
            "toa_s",
            data.px5_toa_s,
            px5_first,
            px5_last,
            np.float64,
            "s",
            "Sparse PX5 event timestamps before manual offset",
            field_progress,
        )

        provenance = handle.create_group("provenance")
        string_dtype = h5py.string_dtype(encoding="utf-8")
        provenance.create_dataset(
            "t3p_files",
            data=np.asarray(data.t3p_files, dtype=object),
            dtype=string_dtype,
        )
        provenance.create_dataset(
            "h5_files",
            data=np.asarray(data.h5_files, dtype=object),
            dtype=string_dtype,
        )
        provenance.create_dataset("raw_pixel_counts", data=data.raw_counts_by_file)
        provenance.create_dataset("file_sizes_bytes", data=data.file_sizes_bytes)
        provenance.create_dataset(
            "heartbeat_records", data=data.heartbeat_records_by_file
        )
        provenance.create_dataset(
            "heartbeat_anchors_used", data=data.heartbeat_anchors_by_file
        )
        provenance.create_dataset("h5_durations_s", data=data.h5_durations_s)
        provenance.create_dataset(
            "active_window_starts_s", data=data.active_window_starts_s
        )
        provenance.create_dataset(
            "active_window_ends_s", data=data.active_window_ends_s
        )
        provenance.create_dataset(
            "acquisition_metadata_json",
            data=json.dumps(data.acquisition_metadata, indent=2),
            dtype=string_dtype,
        )
        configured_exposure = sum(
            max(
                0.0,
                min(end_s, a["offset_s"] + a["configured_duration_s"])
                - max(start_s, a["offset_s"]),
            )
            for a in data.acquisition_metadata
            if a["configured_duration_s"] is not None
        )
        handle.attrs["configured_exposure_in_export_window_s"] = configured_exposure
        handle.attrs["exposure_note"] = (
            "Configured acquisition-window overlap, excluding inter-acquisition gaps; "
            "not a measurement of live time or detector dead time."
        )
        handle.attrs["timing_mode"] = (
            "contiguous_restarted_acquisitions"
            if data.timeline_mode == "contiguous"
            else "trigger_free_restarted_acquisitions"
        )
        handle.attrs["timing_requires_review"] = any(
            a["diagnostics"]["warnings"] for a in data.acquisition_metadata
        )

        qc_group = handle.create_group("qc")
        qc_group.attrs["timeline_bin_s"] = timeline_bin_s
        qc_group.attrs["energy_min_keV"] = energy_min_keV
        qc_group.attrs["energy_max_keV"] = energy_max_keV
        qc_group.attrs["energy_bin_width_keV"] = energy_bin_width_keV
        qc_group.attrs["neighbor_dt_bin_width_ns"] = neighbor_dt_bin_width_ns
        qc_group.attrs["recommended_charge_window_ns"] = (
            data.recommended_charge_window_ns
        )
        qc_group.attrs["selection"] = (
            "Detector image, timeline, and energy spectra use the exported Timepix3 photons"
        )
        qc_group.attrs["time_window_photons"] = qc["time_window_photons"]
        qc_group.attrs["selected_photons"] = exported_photons
        qc_group.attrs["good_energy_photons"] = qc["good_energy_photons"]
        qc_group.attrs["good_energy_photons_definition"] = (
            "Fully calibrated, finite-energy photons in the time window, before energy limits"
        )
        qc_group.attrs["image_photons"] = qc["image_photons"]
        qc_group.create_dataset(
            "hit_map",
            data=qc["hit_map"].astype(np.uint64),
            compression="lzf",
            shuffle=True,
        )
        qc_group.create_dataset("timeline_edges_s", data=qc["timeline_edges_s"])
        qc_group.create_dataset("timeline_counts", data=qc["timeline_counts"])
        qc_group.create_dataset("energy_edges_keV", data=qc["energy_edges_keV"])
        qc_group.create_dataset("energy_counts", data=qc["energy_counts"])
        qc_group.create_dataset(
            "energy_counts_singlet", data=qc["energy_counts_singlet"]
        )
        qc_group.create_dataset(
            "energy_counts_doublet", data=qc["energy_counts_doublet"]
        )
        qc_group.create_dataset(
            "energy_counts_multiplet", data=qc["energy_counts_multiplet"]
        )
        qc_group.create_dataset(
            "neighbor_dt_edges_ns", data=qc["neighbor_dt_edges_ns"]
        )
        qc_group.create_dataset(
            "neighbor_dt_counts", data=qc["neighbor_dt_counts"]
        )
        qc_group.create_dataset(
            "neighbor_dt_fine_counts", data=data.neighbor_dt_fine_counts
        )
        qc_group.attrs["neighbor_dt_fine_step_ns"] = NEIGHBOR_DT_FINE_STEP_NS

        handle.flush()

    os.replace(temporary_path, output_path)
    report_path = output_path + ".timing_report.json"
    report_error = None
    try:
        with open(report_path, "w", encoding="utf-8") as report_file:
            json.dump(
                dict(
                    preprocessor_version=APP_VERSION,
                    timeline_alignment_mode=data.timeline_mode,
                    configured_exposure_in_export_window_s=configured_exposure,
                    recommended_charge_window_ns=data.recommended_charge_window_ns,
                    acquisitions=data.acquisition_metadata,
                ),
                report_file,
                indent=2,
            )
    except OSError as exc:
        report_error = str(exc)
    return {
        "output_path": output_path,
        "timing_report_path": report_path if report_error is None else None,
        "timing_report_error": report_error,
        "exported_photons": exported_photons,
        "time_window_photons": qc["time_window_photons"],
        "configured_exposure_s": configured_exposure,
        "energy_min_keV": energy_min_keV,
        "energy_max_keV": energy_max_keV,
        "exported_px5_events": px5_last - px5_first,
        "file_size_bytes": os.path.getsize(output_path),
        "export_seconds": time.perf_counter() - started,
    }


def default_qc_styles():
    """Plot text is independent of reconstruction and export selections."""
    return {
        "image": {
            "title": "Detector Image",
            "xlabel": "x (pixel)",
            "ylabel": "y (pixel)",
            "colorbar_label": r"$\log_{10}(\mathrm{counts}+1)$",
            "show_energy_range": True,
        },
        "timeline": {
            "title": "Selected-Photon Flux",
            "xlabel": "Contiguous Active ToA (s)",
            "ylabel": "Counts",
            "show_energy_range": True,
            "show_bin_width": True,
        },
        "dt": {
            "title": "Adjacent-Pixel Time-Walk Distribution",
            "xlabel": r"Neighbor $\Delta t$ (ns)",
            "ylabel": "Adjacent Pairs",
            "show_energy_range": False,
            "show_bin_width": True,
        },
        "energy": {
            "title": "Calibrated Cluster-Energy Spectrum",
            "xlabel": "Reconstructed Energy (keV)",
            "ylabel": "Counts",
            "show_energy_range": False,
            "show_bin_width": True,
        },
    }


class PreprocessorApp(ctk.CTk):
    def __init__(self, cpu_workers=None):
        super().__init__()
        self.cpu_workers = cpu_workers
        self.title(APP_NAME)
        self.geometry("1620x930")
        self.minsize(1280, 780)
        self.folder_path = ""
        self.selected_t3p_files = []
        self.calibration_path = ""
        self.processed_data: ProcessedData | None = None
        self.worker_queue = queue.Queue()
        self.worker_running = False
        self.plot_styles = default_qc_styles()
        self.plot_settings_dialog = None
        self.preview_context = None
        self._build_ui()
        self.after(150, self._poll_worker_queue)

    def _build_ui(self):
        ctk.set_appearance_mode("Dark")
        ctk.set_default_color_theme("blue")

        self.sidebar = ctk.CTkScrollableFrame(self, width=415)
        self.sidebar.pack(side="left", fill="y", padx=10, pady=10)
        self.plot_frame = ctk.CTkFrame(self)
        self.plot_frame.pack(
            side="right", fill="both", expand=True, padx=10, pady=10
        )

        ctk.CTkLabel(
            self.sidebar, text=APP_NAME, font=("Arial", 19, "bold")
        ).pack(pady=(10, 4))
        ctk.CTkLabel(
            self.sidebar,
            text=(
                "Parse and reconstruct once; analyze the exported HDF5 file later.\n"
                "Contiguous mode stitches 300 s repeats seamlessly (0..1200 s) "
                "with zero dead-time drops."
            ),
            justify="left",
            wraplength=370,
        ).pack(fill="x", padx=10, pady=(0, 10))

        self.folder_label = ctk.CTkLabel(
            self.sidebar,
            text="No acquisitions selected",
            wraplength=360,
            justify="left",
            text_color="#F5B041",
        )
        self.folder_label.pack(fill="x", padx=10, pady=4)
        self.select_files_button = ctk.CTkButton(
            self.sidebar,
            text="SELECT T3P FILES...",
            command=self._choose_files,
        )
        self.select_files_button.pack(fill="x", padx=10, pady=4)
        self.select_folder_button = ctk.CTkButton(
            self.sidebar,
            text="SELECT ALL T3P IN FOLDER...",
            command=self._choose_folder,
        )
        self.select_folder_button.pack(fill="x", padx=10, pady=4)

        self.calibration_label = ctk.CTkLabel(
            self.sidebar,
            text="No calibration XML selected",
            wraplength=360,
            justify="left",
            text_color="#F5B041",
        )
        self.calibration_label.pack(fill="x", padx=10, pady=(8, 4))
        ctk.CTkButton(
            self.sidebar,
            text="SELECT CALIBRATION XML",
            command=self._choose_calibration,
        ).pack(fill="x", padx=10, pady=4)

        mode_row = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        mode_row.pack(fill="x", padx=10, pady=(8, 3))
        ctk.CTkLabel(mode_row, text="Timeline alignment:").pack(side="left")
        self.timeline_mode_menu = ctk.CTkOptionMenu(
            mode_row,
            values=["Contiguous 300s blocks", "Wall-clock (.info)"],
            width=175,
        )
        self.timeline_mode_menu.set("Contiguous 300s blocks")
        self.timeline_mode_menu.pack(side="right")

        self.threshold_fallback_check = ctk.CTkCheckBox(
            self.sidebar,
            text="Fallback to .info threshold for low-ToT skirt pixels",
        )
        self.threshold_fallback_check.select()
        self.threshold_fallback_check.pack(fill="x", padx=10, pady=(4, 6))

        self.entries = {}
        controls = [
            ("Dataset label:", "dataset_label", "Bomb Out"),
            ("Charge-sharing window (ns):", "charge_window_ns", "150"),
            ("Maximum cluster span (ns):", "maximum_span_ns", "250"),
            ("Export/preview start (s):", "time_start_s", "0"),
            ("Export/preview end (s):", "time_end_s", "1200"),
            ("Timeline bin width (s):", "timeline_bin_s", "1"),
            ("Energy spectrum bin width (keV):", "energy_bin_width_keV", "0.3333333333"),
            ("Time-walk bin width (ns):", "neighbor_dt_bin_width_ns", "2"),
            ("Export/preview energy min (keV):", "energy_min_keV", "0"),
            ("Export/preview energy max (keV):", "energy_max_keV", "60"),
        ]
        for label, key, default in controls:
            row = ctk.CTkFrame(self.sidebar, fg_color="transparent")
            row.pack(fill="x", padx=10, pady=3)
            ctk.CTkLabel(row, text=label).pack(side="left")
            entry = ctk.CTkEntry(row, width=115)
            entry.insert(0, default)
            entry.pack(side="right")
            self.entries[key] = entry

        self.photon_timing_check = ctk.CTkCheckBox(
            self.sidebar, text="Enable Photon Timing Diagnostics (optional)")
        self.photon_timing_check.deselect()
        self.photon_timing_check.pack(fill="x", padx=10, pady=(12, 4))
        ctk.CTkLabel(self.sidebar, text=(
            "Uses the time/energy limits above, frozen at PARSE.\n"
            "Changing limits or diagnostic bins requires PARSE again.\n"
            "No timing correction is applied."), justify="left", wraplength=370
        ).pack(fill="x", padx=10, pady=3)
        self.timing_entries = {}
        for label, key, default in (
            ("Pixel-energy edges (keV):", "edges", "0:60:2"),
            ("Timing histogram step (ns):", "step", "1.5625"),
            ("Min clusters / energy bin:", "minimum", "100"),
        ):
            row = ctk.CTkFrame(self.sidebar, fg_color="transparent")
            row.pack(fill="x", padx=10, pady=3)
            ctk.CTkLabel(row, text=label).pack(side="left")
            entry = ctk.CTkEntry(row, width=140)
            entry.insert(0, default)
            entry.pack(side="right")
            self.timing_entries[key] = entry
        ctk.CTkLabel(self.sidebar, text="Edges: start:stop:step or comma-separated values",
                     wraplength=370).pack(fill="x", padx=10)
        self.timing_button = ctk.CTkButton(self.sidebar,
            text="VIEW / SAVE PHOTON TIMING DIAGNOSTICS", state="disabled",
            command=self._open_photon_timing)
        self.timing_button.pack(fill="x", padx=10, pady=5)

        self.process_button = ctk.CTkButton(
            self.sidebar,
            text="PARSE + CALIBRATE + CLUSTER",
            height=42,
            fg_color="#7D3C98",
            hover_color="#633974",
            command=self._start_processing,
        )
        self.process_button.pack(fill="x", padx=10, pady=(12, 4))

        self.apply_recommended_button = ctk.CTkButton(
            self.sidebar,
            text="USE RECOMMENDED WINDOW & RE-CLUSTER",
            height=34,
            fg_color="#2874A6",
            hover_color="#1F618D",
            state="disabled",
            command=self._apply_recommended_window,
        )
        self.apply_recommended_button.pack(fill="x", padx=10, pady=4)

        self.preview_button = ctk.CTkButton(
            self.sidebar,
            text="REFRESH QC PLOTS",
            height=36,
            state="disabled",
            command=self._render_preview,
        )
        self.preview_button.pack(fill="x", padx=10, pady=4)
        ctk.CTkButton(
            self.sidebar,
            text="FIGURE SETTINGS...",
            command=self._open_plot_settings,
        ).pack(fill="x", padx=10, pady=4)

        self.export_button = ctk.CTkButton(
            self.sidebar,
            text="EXPORT PARSED HDF5",
            height=42,
            fg_color="#1E8449",
            hover_color="#196F3D",
            state="disabled",
            command=self._choose_export_path,
        )
        self.export_button.pack(fill="x", padx=10, pady=5)

        self.status_label = ctk.CTkLabel(
            self.sidebar, text="Ready", wraplength=360, justify="left"
        )
        self.status_label.pack(fill="x", padx=10, pady=(8, 4))
        self.summary_box = ctk.CTkTextbox(
            self.sidebar, height=250, font=("Consolas", 11), state="disabled"
        )
        self.summary_box.pack(fill="both", expand=True, padx=8, pady=(2, 10))
        self._set_summary(
            "Select the T3P acquisitions to process and the detector calibration XML.\n\n"
            "Only the displayed selection will be processed, in r-number order."
        )

        self.figure = Figure(figsize=(12.5, 8.2), constrained_layout=True)
        grid = self.figure.add_gridspec(2, 2, width_ratios=[1.05, 1.35])
        self.image_axis = self.figure.add_subplot(grid[0, 0])
        self.timeline_axis = self.figure.add_subplot(grid[0, 1])
        self.dt_axis = self.figure.add_subplot(grid[1, 0])
        self.energy_axis = self.figure.add_subplot(grid[1, 1])
        self.canvas = FigureCanvasTkAgg(self.figure, master=self.plot_frame)
        toolbar_frame = ctk.CTkFrame(self.plot_frame, fg_color="transparent")
        toolbar_frame.pack(side="bottom", fill="x")
        self.toolbar = NavigationToolbar2Tk(self.canvas, toolbar_frame)
        self.toolbar.update()
        self.canvas.get_tk_widget().pack(side="top", fill="both", expand=True)
        self._draw_empty_axes()

    def _draw_empty_axes(self):
        for axis in (
            self.image_axis,
            self.timeline_axis,
            self.dt_axis,
            self.energy_axis,
        ):
            axis.clear()
            axis.text(
                0.5,
                0.5,
                "Process a dataset to display QC",
                ha="center",
                va="center",
                transform=axis.transAxes,
            )
        self._apply_plot_labels()
        self.canvas.draw()

    def _apply_plot_labels(self):
        context = self.preview_context
        for key, axis in (
            ("image", self.image_axis),
            ("timeline", self.timeline_axis),
            ("dt", self.dt_axis),
            ("energy", self.energy_axis),
        ):
            style = self.plot_styles[key]
            title, ylabel = style["title"], style["ylabel"]
            if (
                title.strip()
                and style.get("show_energy_range")
                and context is not None
            ):
                title += (
                    f" ({context['energy_min']:g}–{context['energy_max']:g} keV)"
                )
            if ylabel.strip() and style.get("show_bin_width") and context is not None:
                if key == "timeline":
                    ylabel += f" / {context['bin_s']:g} s"
                elif key == "dt":
                    ylabel += f" / {context['dt_bin_width_ns']:g} ns"
                elif key == "energy":
                    ylabel += f" / {context['energy_bin_width_keV']:g} keV"
            axis.set_title(title, fontweight="bold")
            axis.set_xlabel(style["xlabel"])
            axis.set_ylabel(ylabel)
        if hasattr(self, "image_colorbar"):
            self.image_colorbar.set_label(
                self.plot_styles["image"]["colorbar_label"]
            )

    def _open_plot_settings(self):
        if (
            self.plot_settings_dialog is not None
            and self.plot_settings_dialog.winfo_exists()
        ):
            self.plot_settings_dialog.lift()
            return
        dialog = ctk.CTkToplevel(self)
        self.plot_settings_dialog = dialog
        dialog.title("QC figure settings")
        dialog.geometry("680x560")
        dialog.minsize(570, 500)
        dialog.transient(self)
        ctk.CTkLabel(
            dialog,
            text=(
                "Edit each plot below. Leave a field empty to hide its label.\n"
                "Uncheck automatic details to display only your text.\n"
                "Use Enter in titles, or \\n in axis labels, for line breaks."
            ),
            justify="left",
            wraplength=610,
        ).pack(fill="x", padx=16, pady=(12, 4))
        buttons = ctk.CTkFrame(dialog, fg_color="transparent")
        buttons.pack(side="bottom", fill="x", padx=12, pady=12)
        tabs = ctk.CTkTabview(dialog)
        tabs.pack(fill="both", expand=True, padx=12, pady=4)
        fields, checks = {}, {}
        for key, name in (
            ("image", "Detector image"),
            ("timeline", "Photon timeline"),
            ("dt", "Time-walk Δt"),
            ("energy", "Energy spectrum"),
        ):
            tab = tabs.add(name)
            body = ctk.CTkScrollableFrame(tab)
            body.pack(fill="both", expand=True)
            body.grid_columnconfigure(1, weight=1)
            fields[key], checks[key] = {}, {}
            style = self.plot_styles[key]
            labels = [
                ("title", "Plot title"),
                ("xlabel", "Horizontal-axis label"),
                ("ylabel", "Vertical-axis label"),
            ]
            if key == "image":
                labels.append(("colorbar_label", "Colorbar label"))
            for row, (field_key, label) in enumerate(labels):
                ctk.CTkLabel(body, text=label).grid(
                    row=row, column=0, sticky="nw", padx=8, pady=8
                )
                if field_key == "title":
                    widget = ctk.CTkTextbox(body, height=75, wrap="word")
                    widget.insert("1.0", style[field_key])
                else:
                    widget = ctk.CTkEntry(body)
                    widget.insert(0, style[field_key].replace("\n", r"\n"))
                widget.grid(row=row, column=1, sticky="ew", padx=8, pady=8)
                fields[key][field_key] = widget
            options = [("show_energy_range", "Append energy range to title")]
            if key in ("timeline", "dt", "energy"):
                options.append(
                    ("show_bin_width", "Append bin width to vertical-axis label")
                )
            for row, (option, label) in enumerate(options, start=len(labels)):
                check = ctk.CTkCheckBox(body, text=label)
                if style.get(option):
                    check.select()
                check.grid(
                    row=row, column=0, columnspan=2, sticky="w", padx=8, pady=10
                )
                checks[key][option] = check

        def restore_defaults():
            for key, style in default_qc_styles().items():
                for field_key, widget in fields[key].items():
                    if field_key == "title":
                        widget.delete("1.0", "end")
                        widget.insert("1.0", style[field_key])
                    else:
                        widget.delete(0, "end")
                        widget.insert(0, style[field_key].replace("\n", r"\n"))
                for option, check in checks[key].items():
                    check.select() if style.get(option) else check.deselect()

        def apply():
            previous = self.plot_styles
            updated = {}
            for key, widgets in fields.items():
                updated[key] = {
                    field_key: (
                        widget.get("1.0", "end-1c")
                        if field_key == "title"
                        else widget.get().replace(r"\n", "\n")
                    )
                    for field_key, widget in widgets.items()
                }
                updated[key].update(
                    {
                        option: bool(check.get())
                        for option, check in checks[key].items()
                    }
                )
            try:
                self.plot_styles = updated
                self._apply_plot_labels()
                self.canvas.draw()
            except Exception as exc:
                self.plot_styles = previous
                self._apply_plot_labels()
                self.canvas.draw_idle()
                messagebox.showerror("Figure settings", str(exc), parent=dialog)

        ctk.CTkButton(
            buttons, text="Restore defaults", command=restore_defaults
        ).pack(side="left", padx=4)
        ctk.CTkButton(
            buttons, text="Close", width=90, command=dialog.destroy
        ).pack(side="right", padx=4)
        ctk.CTkButton(buttons, text="Apply", width=90, command=apply).pack(
            side="right", padx=4
        )
        dialog.bind("<Escape>", lambda event: dialog.destroy())

    def _set_summary(self, text):
        self.summary_box.configure(state="normal")
        self.summary_box.delete("0.0", "end")
        self.summary_box.insert("0.0", text)
        self.summary_box.configure(state="disabled")

    def _set_acquisition_selection(self, paths):
        paths = sorted(
            set(os.path.abspath(p) for p in paths), key=acquisition_file_key
        )
        if not paths:
            return
        if len({str(Path(p).parent) for p in paths}) != 1:
            raise ValueError("Choose files from the same dataset folder.")
        self.folder_path = str(Path(paths[0]).parent)
        self.selected_t3p_files = paths
        self.processed_data = None
        self.preview_context = None
        self._set_busy(False)
        self._draw_empty_axes()
        names = "\n".join(Path(p).name for p in paths)
        self.folder_label.configure(
            text=f"{len(paths)} selected acquisition(s):\n{names}",
            text_color="#58D68D",
        )
        self._set_summary(
            "Selected files in processing order:\n"
            + names
            + "\n\nContiguous mode stitches active exposures seamlessly (0..N*300 s)."
        )
        if self.entries["dataset_label"].get().strip() in ("", "Bomb Out"):
            self._replace_entry("dataset_label", Path(self.folder_path).name)

    def _choose_files(self):
        if self.worker_running:
            return
        paths = filedialog.askopenfilenames(
            title="Select T3P acquisitions (Ctrl/Shift for multiple)",
            filetypes=[("Timepix3 data", "*.t3p"), ("All files", "*.*")],
        )
        if paths:
            try:
                self._set_acquisition_selection(paths)
            except Exception as exc:
                messagebox.showerror(APP_NAME, str(exc))

    def _choose_folder(self):
        if self.worker_running:
            return
        folder = filedialog.askdirectory(
            title="Select all T3P acquisitions in a folder"
        )
        if not folder:
            return
        try:
            paths = [
                str(p)
                for p in Path(folder).iterdir()
                if p.is_file() and p.suffix.lower() == ".t3p"
            ]
            if not paths:
                raise ValueError("No T3P files found in this folder.")
            self._set_acquisition_selection(paths)
        except Exception as exc:
            messagebox.showerror(APP_NAME, str(exc))

    def _choose_calibration(self):
        if self.worker_running:
            return
        path = filedialog.askopenfilename(
            title="Select detector calibration XML",
            filetypes=[("XML calibration", "*.xml"), ("All files", "*.*")],
        )
        if not path:
            return
        self.calibration_path = path
        self.processed_data = None
        self.preview_context = None
        self._set_busy(False)
        self._draw_empty_axes()
        self.calibration_label.configure(text=path, text_color="#58D68D")

    def _replace_entry(self, key, value):
        entry = self.entries[key]
        entry.delete(0, "end")
        entry.insert(0, str(value))

    def _float_entry(self, key):
        try:
            value = float(self.entries[key].get())
        except ValueError as exc:
            raise ValueError(f"Invalid value for {key}") from exc
        if not np.isfinite(value):
            raise ValueError(f"Use a finite number for {key}")
        return value

    def _set_busy(self, busy, action="Processing..."):
        self.worker_running = busy
        self.timing_button.configure(state=("normal" if not busy and
            self.processed_data is not None and self.processed_data.photon_timing is not None
            else "disabled"))
        self.photon_timing_check.configure(state="disabled" if busy else "normal")
        for entry in self.timing_entries.values():
            entry.configure(state="disabled" if busy else "normal")
        state = "disabled" if busy else "normal"
        self.process_button.configure(state=state)
        self.select_files_button.configure(state=state)
        self.select_folder_button.configure(state=state)
        if self.processed_data is not None and not busy:
            self.preview_button.configure(state="normal")
            self.export_button.configure(state="normal")
            self.apply_recommended_button.configure(state="normal")
        else:
            self.preview_button.configure(state="disabled")
            self.export_button.configure(state="disabled")
            self.apply_recommended_button.configure(state="disabled")
        self.status_label.configure(text=action if busy else "Ready")

    def _apply_recommended_window(self):
        if self.processed_data is None or self.worker_running:
            return
        rec_win = self.processed_data.recommended_charge_window_ns
        rec_span = max(rec_win + 50.0, round(rec_win * 1.6 / 10.0) * 10.0)
        self._replace_entry("charge_window_ns", f"{rec_win:g}")
        self._replace_entry("maximum_span_ns", f"{rec_span:g}")
        self._start_processing()

    def _start_processing(self):
        if self.worker_running:
            return
        if not self.selected_t3p_files:
            messagebox.showerror(APP_NAME, "Select T3P acquisitions first.")
            return
        if not self.calibration_path:
            messagebox.showerror(APP_NAME, "Select a calibration XML first.")
            return
        try:
            charge_window = self._float_entry("charge_window_ns")
            maximum_span = self._float_entry("maximum_span_ns")
            timing_config = self._read_photon_timing_config() if self.photon_timing_check.get() else None
            if timing_config is not None:
                timing_config.validate(maximum_span)
            if charge_window <= 0.0 or maximum_span < charge_window:
                raise ValueError(
                    "Use a positive charge-sharing window and a maximum span "
                    "that is at least as large."
                )
        except Exception as exc:
            messagebox.showerror(APP_NAME, str(exc))
            return

        timeline_mode = (
            "contiguous"
            if self.timeline_mode_menu.get().startswith("Contiguous")
            else "wall_clock"
        )
        use_fallback = bool(self.threshold_fallback_check.get())

        self._set_busy(True, "Starting one-time preprocessing...")
        self._set_summary("Preprocessing is running in the background...")
        threading.Thread(
            target=self._processing_worker,
            args=(charge_window, maximum_span, timeline_mode, use_fallback, timing_config),
            daemon=True,
        ).start()

    def _processing_worker(
        self, charge_window, maximum_span, timeline_mode, use_fallback, timing_config=None
    ):
        try:
            data = process_dataset(
                self.folder_path,
                self.calibration_path,
                charge_window,
                maximum_span,
                cpu_workers=self.cpu_workers,
                selected_files=tuple(self.selected_t3p_files),
                timeline_mode=timeline_mode,
                use_threshold_fallback=use_fallback,
                photon_timing_config=timing_config,
                progress_callback=lambda message: self.worker_queue.put(
                    ("status", message)
                ),
            )
            self.worker_queue.put(("processed", data))
        except Exception:
            self.worker_queue.put(("error", traceback.format_exc()))

    def _poll_worker_queue(self):
        try:
            while True:
                event, payload = self.worker_queue.get_nowait()
                if event == "status":
                    self.status_label.configure(text=payload)
                elif event == "processed":
                    self.processed_data = payload
                    self._after_processing()
                elif event == "exported":
                    self._after_export(payload)
                elif event == "error":
                    self._set_busy(False)
                    self._set_summary(payload)
                    messagebox.showerror(
                        APP_NAME,
                        "The operation failed. Full details are shown in the sidebar.",
                    )
        except queue.Empty:
            pass
        self.after(150, self._poll_worker_queue)

    def _after_processing(self):
        data = self.processed_data
        if data is None or len(data.toa_s) == 0:
            self._set_busy(False)
            messagebox.showerror(APP_NAME, "No reconstructed photons were produced.")
            return
        if (
            data.timeline_mode == "contiguous"
            and len(data.active_window_ends_s) > 0
        ):
            time_start = 0.0
            time_end = float(data.active_window_ends_s[-1])
        else:
            time_start = float(data.toa_s[0])
            time_end = float(data.toa_s[-1])
        if data.photon_timing is not None:
            time_start = data.photon_timing.config.start_s
            time_end = data.photon_timing.config.end_s
        self._replace_entry("time_start_s", f"{time_start:.9g}")
        self._replace_entry("time_end_s", f"{time_end:.9g}")
        if data.photon_timing is not None:
            self._replace_entry("time_start_s", repr(data.photon_timing.config.start_s))
            self._replace_entry("time_end_s", repr(data.photon_timing.config.end_s))
        self._set_busy(False)
        self._render_preview()
        warnings = [
            f"{a['filename']}: {w}"
            for a in data.acquisition_metadata
            for w in a["diagnostics"]["warnings"]
        ]
        if warnings:
            messagebox.showwarning("Timing needs review", "\n".join(warnings))

    def _validated_qc_inputs(self):
        data = self.processed_data
        if data is None:
            raise ValueError("No processed dataset is available")
        start_s = self._float_entry("time_start_s")
        end_s = self._float_entry("time_end_s")
        timeline_bin_s = self._float_entry("timeline_bin_s")
        energy_min = self._float_entry("energy_min_keV")
        energy_max = self._float_entry("energy_max_keV")
        energy_bin_width = self._float_entry("energy_bin_width_keV")
        dt_bin_width = self._float_entry("neighbor_dt_bin_width_ns")
        validate_energy_bounds(energy_min, energy_max)
        plot_histogram_edges(energy_min, energy_max, energy_bin_width, "Energy spectrum")
        plot_histogram_edges(0.0, NEIGHBOR_DT_MAX_NS, dt_bin_width, "Time-walk")
        if timeline_bin_s <= 0.0:
            raise ValueError("Timeline bin width must be positive")
        min_bound = 0.0 if data.timeline_mode == "contiguous" else float(data.toa_s[0])
        max_bound = (
            float(data.active_window_ends_s[-1])
            if (data.timeline_mode == "contiguous" and len(data.active_window_ends_s))
            else float(data.toa_s[-1])
        )
        if data.photon_timing is None and (start_s < min_bound or end_s > max_bound):
            start_s = max(start_s, min_bound)
            end_s = min(end_s, max_bound)
            self._replace_entry("time_start_s", f"{start_s:.12g}")
            self._replace_entry("time_end_s", f"{end_s:.12g}")
        if end_s <= start_s:
            raise ValueError("End time must be greater than start time")
        return (start_s, end_s, timeline_bin_s, energy_min, energy_max,
                energy_bin_width, dt_bin_width)

    def _render_preview(self):
        if self.processed_data is None:
            return
        try:
            start_s, end_s, bin_s, energy_min, energy_max, energy_width, dt_width = (
                self._validated_qc_inputs()
            )
            self.status_label.configure(text="Building lightweight QC plots...")
            self.update_idletasks()
            qc = compute_qc(
                self.processed_data,
                start_s,
                end_s,
                bin_s,
                energy_min,
                energy_max,
                energy_bin_width_keV=energy_width,
                neighbor_dt_bin_width_ns=dt_width,
            )
        except Exception as exc:
            messagebox.showerror(APP_NAME, str(exc))
            return

        data = self.processed_data
        self.image_axis.clear()
        self.timeline_axis.clear()
        self.dt_axis.clear()
        self.energy_axis.clear()

        # 1. Detector 2D Hit Map
        image = self.image_axis.imshow(
            np.log10(qc["hit_map"].T + 1.0),
            origin="lower",
            extent=[0, SENSOR_WIDTH, 0, SENSOR_HEIGHT],
            cmap="viridis",
            aspect="equal",
        )
        if not hasattr(self, "image_colorbar"):
            self.image_colorbar = self.figure.colorbar(
                image, ax=self.image_axis, fraction=0.046, pad=0.04
            )
        else:
            self.image_colorbar.update_normal(image)

        # 2. Selected-Photon Flux Timeline (with acquisition boundary markers)
        centers = 0.5 * (
            qc["timeline_edges_s"][:-1] + qc["timeline_edges_s"][1:]
        )
        self.timeline_axis.plot(
            centers, qc["timeline_counts"], linewidth=1.25, label="Selected flux"
        )
        for boundary_s in data.active_window_starts_s[1:]:
            if start_s < boundary_s < end_s:
                self.timeline_axis.axvline(
                    boundary_s,
                    color="#E74C3C",
                    linestyle="--",
                    linewidth=0.9,
                    alpha=0.7,
                )
        self.timeline_axis.grid(True, alpha=0.25)
        self.timeline_axis.set_xlim(start_s, end_s)

        # 3. Adjacent-Pixel Delta-t Time-Walk Distribution (0..500 ns)
        dt_centers = 0.5 * (
            qc["neighbor_dt_edges_ns"][:-1] + qc["neighbor_dt_edges_ns"][1:]
        )
        self.dt_axis.step(
            dt_centers,
            qc["neighbor_dt_counts"],
            where="mid",
            color="#2E86C1",
            linewidth=1.35,
            label="Adjacent hits",
        )
        self.dt_axis.axvline(
            data.charge_window_ns,
            color="#E74C3C",
            linestyle="-",
            linewidth=1.5,
            label=f"Active window ({data.charge_window_ns:g} ns)",
        )
        self.dt_axis.axvline(
            data.recommended_charge_window_ns,
            color="#27AE60",
            linestyle="--",
            linewidth=1.5,
            label=f"99.5% knee ({data.recommended_charge_window_ns:g} ns)",
        )
        if np.any(qc["neighbor_dt_counts"] > 0):
            self.dt_axis.set_yscale("log")
        self.dt_axis.set_xlim(0.0, NEIGHBOR_DT_MAX_NS)
        self.dt_axis.grid(True, alpha=0.25)
        self.dt_axis.legend(loc="upper right", fontsize=8)

        # 4. Calibrated Cluster-Energy Spectrum decomposed by Cluster Size
        energy_centers = 0.5 * (
            qc["energy_edges_keV"][:-1] + qc["energy_edges_keV"][1:]
        )
        p_tot = (
            f" (peak {qc['peak_total_keV']:.1f} keV)"
            if qc["peak_total_keV"] is not None
            else ""
        )
        p_sng = (
            f" (peak {qc['peak_singlet_keV']:.1f} keV)"
            if qc["peak_singlet_keV"] is not None
            else ""
        )
        p_dbl = (
            f" (peak {qc['peak_doublet_keV']:.1f} keV)"
            if qc["peak_doublet_keV"] is not None
            else ""
        )
        self.energy_axis.step(
            energy_centers,
            qc["energy_counts"],
            where="mid",
            linewidth=1.5,
            color="#1F618D",
            label=f"Total{p_tot}",
        )
        self.energy_axis.step(
            energy_centers,
            qc["energy_counts_singlet"],
            where="mid",
            linewidth=1.1,
            linestyle="--",
            color="#27AE60",
            label=f"1-px singlets{p_sng}",
        )
        self.energy_axis.step(
            energy_centers,
            qc["energy_counts_doublet"],
            where="mid",
            linewidth=1.1,
            linestyle=":",
            color="#D35400",
            label=f"2-px doublets{p_dbl}",
        )
        self.energy_axis.step(
            energy_centers,
            qc["energy_counts_multiplet"],
            where="mid",
            linewidth=1.0,
            linestyle="-.",
            color="#8E44AD",
            label="3+ px multiplets",
        )
        self.energy_axis.grid(True, alpha=0.25)
        self.energy_axis.set_xlim(energy_min, energy_max)
        self.energy_axis.legend(loc="upper right", fontsize=8)

        self.preview_context = {
            "bin_s": bin_s,
            "energy_min": energy_min,
            "energy_max": energy_max,
            "energy_bin_width_keV": energy_width,
            "dt_bin_width_ns": dt_width,
        }
        self._apply_plot_labels()
        self.canvas.draw()

        singlets = int(np.count_nonzero(data.cluster_size == 1))
        doublets = int(np.count_nonzero(data.cluster_size == 2))
        multiplets = int(np.count_nonzero(data.cluster_size >= 3))
        bad_clusters = int(np.count_nonzero(data.bad_energy_pixels > 0))
        active_exposure = sum(
            max(
                0.0,
                min(end_s, a["offset_s"] + a["configured_duration_s"])
                - max(start_s, a["offset_s"]),
            )
            for a in data.acquisition_metadata
            if a["configured_duration_s"] is not None
        )
        summary = [
            "--- ONE-TIME PROCESSING COMPLETE ---",
            f"Timeline mode: {data.timeline_mode}",
            f"Raw pixel events: {data.raw_pixel_events:,}",
            f"Reconstructed photons: {len(data.toa_s):,}",
            f"1-px / 2-px / 3+px: {singlets:,} / {doublets:,} / {multiplets:,}",
            f"Active charge window: {data.charge_window_ns:g} ns (span {data.maximum_span_ns:g} ns)",
            f"Measured 99.5% time-walk knee: {data.recommended_charge_window_ns:g} ns",
            f"Clusters with uncalibrated pixels: {bad_clusters:,}",
            f"Span-rejected neighbor links: {data.span_rejected_links:,}",
            f"T3P parse / clock unwrap: {data.t3p_seconds:.3f} s",
            f"Calibration / clustering: {data.reconstruction_seconds:.3f} s",
            "",
            "--- CURRENT EXPORT SELECTION ---",
            f"Time window: {start_s:.9g} to {end_s:.9g} s",
            f"Active detector exposure: {active_exposure:.6g} s",
            f"Photons before energy cut: {qc['time_window_photons']:,}",
            f"Excluded (uncalibrated): {qc['invalid_energy_photons']:,}",
            f"Excluded (outside energy range): {qc['out_of_range_photons']:,}",
            f"Photons to export: {qc['selected_photons']:,}",
            f"Energy window: {energy_min:g}–{energy_max:g} keV (inclusive)",
        ]
        if qc["peak_total_keV"] is not None:
            summary.append(
                f"Spectrum peaks (Tot / 1px / 2px): "
                f"{qc['peak_total_keV']:.2f} / "
                f"{(qc['peak_singlet_keV'] or 0.0):.2f} / "
                f"{(qc['peak_doublet_keV'] or 0.0):.2f} keV"
            )
        self._set_summary("\n".join(summary))
        self.status_label.configure(text="QC plots updated")

    def _read_photon_timing_config(self):
        text = self.timing_entries["edges"].get().strip()
        if ":" in text:
            parts = text.split(":")
            if len(parts) != 3:
                raise ValueError("Pixel-energy bins must be start:stop:step or comma-separated edges.")
            lo, hi, step = map(float, parts)
            if not all(np.isfinite(v) for v in (lo, hi, step)) or step <= 0 or hi <= lo:
                raise ValueError("Use finite increasing energy limits and a positive step.")
            count = (hi - lo) / step
            if count > 256 or abs(count - round(count)) > 1e-8:
                raise ValueError("Energy range must contain an integer number (1-256) of bins.")
            edges = tuple(np.linspace(lo, hi, int(round(count)) + 1))
        else:
            edges = tuple(float(v.strip()) for v in text.split(","))
        return PhotonTimingConfig(
            start_s=self._float_entry("time_start_s"), end_s=self._float_entry("time_end_s"),
            energy_min_keV=self._float_entry("energy_min_keV"),
            energy_max_keV=self._float_entry("energy_max_keV"),
            energy_edges_keV=edges, histogram_step_ns=float(self.timing_entries["step"].get()),
            min_clusters_per_bin=int(self.timing_entries["minimum"].get()))

    def _check_photon_timing_selection(self):
        data = self.processed_data
        if data is not None and data.photon_timing is not None:
            if self._read_photon_timing_config() != data.photon_timing.config:
                raise ValueError("Time/energy limits or diagnostic bins changed after reconstruction. "
                    "Enable Photon Timing Diagnostics and run PARSE again to match this selection.")

    def _open_photon_timing(self):
        if self.worker_running or self.processed_data is None:
            return
        try:
            self._check_photon_timing_selection()
            report = photon_timing_report(self.processed_data)
        except Exception as exc:
            messagebox.showerror("Photon Timing Diagnostics", str(exc))
            return
        data = self.processed_data  # keep the displayed snapshot even if re-parsed later
        dialog = ctk.CTkToplevel(self)
        dialog.title("Photon Timing Diagnostics - relative measurements only")
        dialog.geometry("1380x950")
        buttons = ctk.CTkFrame(dialog)
        buttons.pack(side="top", fill="x", padx=8, pady=4)
        tabs = ctk.CTkTabview(dialog)
        tabs.pack(fill="both", expand=True, padx=8, pady=4)
        figures = []
        canvases = []
        for p, label in enumerate(("Before energy selection", "After energy selection")):
            tab = tabs.add(label)
            figure = photon_timing_figure(data, p)
            figures.append(figure)
            canvas = FigureCanvasTkAgg(figure, master=tab)
            toolbar = NavigationToolbar2Tk(canvas, tab)
            toolbar.update()
            canvas.get_tk_widget().pack(fill="both", expand=True)
            canvas.draw()
            canvases.append(canvas)
        notes = tabs.add("Report and warnings")
        box = ctk.CTkTextbox(notes, font=("Consolas", 11))
        box.pack(fill="both", expand=True)
        box.insert("1.0", json.dumps(report, indent=2, allow_nan=False))
        box.configure(state="disabled")

        def save_report():
            path = filedialog.asksaveasfilename(parent=dialog,
                title="Save compact photon timing report", defaultextension=".json",
                initialfile="photon_timing_diagnostics.json", filetypes=[("JSON", "*.json")])
            if path:
                try:
                    export_photon_timing_report(path, data)
                    messagebox.showinfo("Photon Timing Diagnostics", "Saved: " + path, parent=dialog)
                except Exception as exc:
                    messagebox.showerror("Photon Timing Diagnostics", str(exc), parent=dialog)

        def save_plots():
            folder = filedialog.askdirectory(parent=dialog, title="Save diagnostic PNG plots")
            if folder:
                try:
                    for fig, name in zip(figures, ("before", "after")):
                        fig.savefig(Path(folder) / ("photon_timing_" + name + ".png"), dpi=160)
                    messagebox.showinfo("Photon Timing Diagnostics", "Saved both PNG figures.", parent=dialog)
                except Exception as exc:
                    messagebox.showerror("Photon Timing Diagnostics", str(exc), parent=dialog)

        ctk.CTkButton(buttons, text="SAVE COMPACT JSON", command=save_report).pack(side="left", padx=5)
        ctk.CTkButton(buttons, text="SAVE BOTH PNG PLOTS", command=save_plots).pack(side="left", padx=5)
        ctk.CTkLabel(buttons, text="No time-walk correction; percentile bands are spreads, not confidence intervals.").pack(side="left", padx=8)
        dialog._timing_canvases = canvases

    def _choose_export_path(self):
        if self.processed_data is None or self.worker_running:
            return
        try:
            inputs = self._validated_qc_inputs()
            self._check_photon_timing_selection()
        except Exception as exc:
            messagebox.showerror(APP_NAME, str(exc))
            return
        dataset_label = (
            self.entries["dataset_label"].get().strip() or "IFM dataset"
        )
        safe_label = re.sub(r"[^A-Za-z0-9._-]+", "_", dataset_label).strip("_")
        default_name = f"{safe_label or 'ifm'}_parsed.h5"
        output_path = filedialog.asksaveasfilename(
            title="Save parsed photon dataset",
            defaultextension=".h5",
            initialfile=default_name,
            filetypes=[("HDF5", "*.h5"), ("All files", "*.*")],
        )
        if not output_path:
            return

        self._set_busy(True, "Exporting parsed HDF5...")
        threading.Thread(
            target=self._export_worker,
            args=(output_path, dataset_label, inputs),
            daemon=True,
        ).start()

    def _export_worker(self, output_path, dataset_label, inputs):
        try:
            result = export_processed_hdf5(
                output_path,
                self.processed_data,
                dataset_label,
                *inputs,
                progress_callback=lambda message: self.worker_queue.put(
                    ("status", message)
                ),
            )
            if self.processed_data.photon_timing is not None:
                try:
                    path = output_path + ".photon_timing_diagnostics.json"
                    export_photon_timing_report(path, self.processed_data)
                    result["photon_timing_report_path"] = path
                except Exception as exc:
                    # The original HDF5 export already succeeded. Report separately.
                    result["photon_timing_report_error"] = str(exc)
            self.worker_queue.put(("exported", result))
        except Exception:
            self.worker_queue.put(("error", traceback.format_exc()))

    def _after_export(self, result):
        self._set_busy(False)
        size_gib = result["file_size_bytes"] / (1024**3)
        message = (
            f"Export complete\n\n{result['output_path']}\n\n"
            f"Photons saved: {result['exported_photons']:,} "
            f"of {result['time_window_photons']:,} in the time window\n"
            f"Active exposure time: {result['configured_exposure_s']:.6g} s\n"
            f"Energy: {result['energy_min_keV']:g}–"
            f"{result['energy_max_keV']:g} keV (inclusive)\n"
            f"File size: {size_gib:.3f} GiB\n"
            f"QC and export time: {result['export_seconds']:.3f} s\n"
            f"Timing report: {result.get('timing_report_path') or 'embedded in HDF5 only'}"
        )
        if result.get("photon_timing_report_path"):
            message += "\nPhoton timing diagnostics: " + result["photon_timing_report_path"]
        if result.get("photon_timing_report_error"):
            message += "\nHDF5 saved, but photon timing diagnostics failed: " + result["photon_timing_report_error"]
        self.status_label.configure(text="Export complete")
        messagebox.showinfo(APP_NAME, message)


def main():
    parser = argparse.ArgumentParser(description="IFM parallel CPU preprocessor")
    parser.add_argument(
        "--cpu-workers",
        type=int,
        help="CPU worker budget (default: available physical cores on Linux)",
    )
    args = parser.parse_args()
    if args.cpu_workers is not None and args.cpu_workers < 1:
        parser.error("--cpu-workers must be at least one")
    app = PreprocessorApp(args.cpu_workers)
    app.mainloop()


if __name__ == "__main__":
    main()
