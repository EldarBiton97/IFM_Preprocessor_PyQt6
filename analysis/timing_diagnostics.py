"""Timing diagnostics for reconstructed Timepix3 photon clusters.

All numerical functions in this module are extracted verbatim from the original
v1.4.1 preprocessor. Their diagnostic results are observational: they do not
change photon-cluster membership, energy or timestamp.

Two measurements live here:
* Neighbor-pixel delta-t histograms (including the 1.5625 ns fine histogram).
* Optional per-cluster timing distributions and report/figure generation.

The protected charge-sharing algorithm calls _observe_photon_timing after a
cluster is finalized. This observer does not return modified cluster values.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np
from numba import njit
from matplotlib.figure import Figure

APP_VERSION = "1.4.1"
NEIGHBOR_DT_MAX_NS = 500.0
NEIGHBOR_DT_BINS = 250
NEIGHBOR_DT_FINE_STEP_NS = 1.5625
NEIGHBOR_DT_FINE_BINS = int(round(NEIGHBOR_DT_MAX_NS / NEIGHBOR_DT_FINE_STEP_NS)) + 1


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


def photon_timing_figure(data, population=0, *, figure=None, axes=None):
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
    fig = figure if figure is not None else Figure(figsize=(13, 9), constrained_layout=True)
    if axes is None:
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
