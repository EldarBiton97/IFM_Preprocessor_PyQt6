"""Physical single-channel inspection using the same raw reader and busy model."""

from dataclasses import asdict

import numpy as np
from numba import njit, types
from numba.typed import Dict

from analysis.counting_models import poisson_additional, segment_edges
from analysis.dead_time_diagnostics import (
    SOURCE,
    N,
    capture,
    check_cancel,
    detector_map,
    provenance,
    raw_files,
)
from analysis.pair_histograms import TICK_NS
from analysis.spatial_spectra import CHUNK
from analysis.spot_stability import pixel_info, rate_spectra

PERCENTILES = (1, 5, 50, 95, 99)
EXACT_LIMIT = 500_000


def quantiles(values, weights):
    """Linear interpolation between order statistics of a weighted histogram."""
    n = int(weights.sum())
    if not n:
        return {f"p{p}": None for p in PERCENTILES}
    positions = np.array(PERCENTILES) * (n - 1) / 100
    cumulative = weights.cumsum()
    a = values[np.searchsorted(cumulative, np.floor(positions), "right")]
    b = values[np.searchsorted(cumulative, np.ceil(positions), "right")]
    return {f"p{p}": v for p, v in zip(PERCENTILES, a + (b - a) * (positions % 1))}


@njit(cache=True, nogil=True)
def _add_ticks(hist, values):
    for value in values:
        k = int(np.rint(value / TICK_NS))
        hist[k] = hist.get(k, 0) + 1


@njit(cache=True, nogil=True)
def _tick_counts(hist):
    ticks = np.empty(len(hist), np.int64)
    counts = np.empty_like(ticks)
    for i, (tick, count) in enumerate(hist.items()):
        ticks[i], counts[i] = tick, count
    return ticks, counts


class Gaps:
    """Exact order statistics without retaining a growing list of separations.

    For long streams store multiplicities per distinct native tick difference.
    Missing ticks cost no memory. K distinct positive gaps require at least
    K*(K+1)/2 ticks of total acquisition time.
    """

    def __init__(self):
        self.hist = None
        self.parts = []
        self.total = self.count = 0

    def add(self, gaps):
        if not len(gaps):
            return
        self.total += gaps.sum()
        self.count += len(gaps)
        if self.count <= EXACT_LIMIT:
            self.parts.append(gaps)
        else:
            if self.hist is None:
                self.hist = Dict.empty(key_type=types.int64, value_type=types.int64)
                _add_ticks(self.hist, np.concatenate(self.parts) if self.parts else gaps[:0])
                self.parts.clear()
            _add_ticks(self.hist, gaps)

    def stats(self):
        if self.hist is None:
            values = np.concatenate(self.parts) if self.parts else None
            results = np.percentile(values, PERCENTILES) if self.parts else [None] * len(PERCENTILES)
            pct = dict(zip((f"p{k}" for k in PERCENTILES), results))
        else:
            ticks, counts = _tick_counts(self.hist)
            order = np.argsort(ticks)
            pct = quantiles(ticks[order] * TICK_NS, counts[order])
        return dict(gaps=self.count, mean_ns=self.total / self.count if self.count else None, **pct)


def _rates(n, exposure, busy, eligible, warnings, supplied):
    obs = n / exposure if exposure else None
    return dict(
        observed_reference=obs,
        supplied=supplied,
        inferred_nonparalyzable=n / (exposure - busy)
        if (eligible and not warnings and n and exposure and exposure > busy)
        else None,
    )


def _probabilities(rates, recovery, hist):
    n = hist.sum()
    return {
        k: float(np.dot(poisson_additional(rate, recovery), hist) / n) if n and rate is not None else None
        for k, rate in rates.items()
    }


def pixel_report(
    data,
    cfg,
    x,
    y,
    segment_s=10.0,
    supplied_hz=None,
    acquisitions=None,
    progress=None,
    cancelled=None,
    rois=None,
):
    if (
        x not in range(512)
        or y not in range(256)
        or not np.isfinite(segment_s)
        or segment_s < 0
        or (supplied_hz is not None and (not np.isfinite(supplied_hz) or supplied_hz < 0))
    ):
        raise ValueError("Use detector coordinates, nonnegative seconds and optional nonnegative Hz.")
    gap_edges = cfg.edges()
    target = int(detector_map(np.arange(N))[y, x])
    tot_ns = np.arange(1024) * cfg.tot_tick_ns
    recovery = tot_ns + cfg.overhead_ns
    # Extended time range for waits, independent of the display cutoff.
    upper = max(1e12, (cfg.end_s - cfg.start_s + 1) * 1e9)
    wait_edges = np.r_[np.linspace(-recovery[-1], 0.0, 65), np.geomspace(TICK_NS, upper, 300)]
    recovery_edges = np.linspace(recovery[0], recovery[-1], 129)
    density_edges = np.linspace(0.0, cfg.gap_max_ns, 129)
    all_gaps = Gaps()
    hist = np.zeros(len(gap_edges) - 1, np.int64)
    durations = np.zeros(1024, np.int64)
    waits = np.zeros(len(wait_edges) - 1, np.int64)
    density = np.zeros((128, 128), np.int64)
    curves = {}
    totals = np.zeros(6, np.int64)
    audit, segments, segment_tot = [], [], []
    exposure = busy_seconds = eligible_seconds = eligible_hits = 0
    for acq, bounds, t, tot, idx in raw_files(data, cfg, acquisitions, progress, cancelled):
        audit.append(acq)
        lo, hi = bounds[1]
        acq.update(local_start_s=lo, local_end_s=hi)
        if hi <= lo:
            acq["omitted"] = "No overlap with preview."
            del t, tot, idx
            continue
        if progress:
            progress(f"{acq['filename']} · inspecting physical pixel ({x}, {y})…")
        known = acq["configured_duration_s"] is not None
        edges = segment_edges(lo, hi, segment_s if known else 0.0, 5000)
        seg_busy = np.zeros(len(edges) - 1)
        history = np.zeros((2, N), np.int64)
        counts, busy, gaps, overflow = capture(
            t,
            tot,
            idx,
            lo,
            hi,
            cfg.overhead_ns,
            cfg.tot_tick_ns,
            cfg.gap_bin_ns,
            len(hist),
            cfg.tolerance_ns,
            history,
            target,
            edges,
            seg_busy,
        )
        c = counts[:, target]
        dt = hi - lo if known else None
        n = int(c[0])
        eligible = bool(known and c[5] == 0 and busy[target] < dt)
        if known:
            exposure += dt
            busy_seconds += busy[target]
        if eligible:
            eligible_seconds += dt
            eligible_hits += n
        totals += c
        hist += gaps
        rates = _rates(n, dt, busy[target], eligible, acq["timing_warnings"], supplied_hz)
        pulse_hist = np.zeros(1024, np.int64)
        file_waits = np.zeros_like(waits)
        bounds_idx = np.searchsorted(t, edges)
        previous = None
        # Keep the last pre-cut pulse even if a long empty interval preceded the cut.
        for stop in range(bounds_idx[0], 0, -CHUNK):
            check_cancel(cancelled)
            start = max(0, stop - CHUNK)
            match = np.flatnonzero(idx[start:stop] == target)
            if len(match):
                k = start + match[-1]
                previous = (t[k], int(tot[k]))
                break
        for j, (left, right) in enumerate(zip(edges, edges[1:])):
            check_cancel(cancelled)
            stats = Gaps()
            pulses = np.zeros(1024, np.int64)
            for first in range(bounds_idx[j], bounds_idx[j + 1], CHUNK):
                check_cancel(cancelled)
                sl = slice(first, min(bounds_idx[j + 1], first + CHUNK))
                found = idx[sl] == target
                if not found.any():
                    continue
                times, values = t[sl][found], tot[sl][found].astype(np.int64)
                pulses += np.bincount(values, minlength=1024)
                if previous is not None:
                    times = np.r_[previous[0], times]
                    values = np.r_[previous[1], values]
                previous = (times[-1], values[-1])
                delta = np.rint(np.diff(times) * 1e9 / TICK_NS) * TICK_NS
                tau = recovery[values[:-1]]
                stats.add(delta)
                all_gaps.add(delta)
                file_waits += np.histogram(delta - tau, wait_edges)[0]
                density += np.histogram2d(tau, delta, (recovery_edges, density_edges))[0].astype(np.int64)
            pulse_hist += pulses
            if known:
                segment_tot.append(pulses.reshape(64, 16).sum(axis=1))
                segments.append(
                    dict(
                        acquisition_index=acq["acquisition_index"],
                        start_s=acq["offset_s"] + left,
                        end_s=acq["offset_s"] + right,
                        hits=int(pulses.sum()),
                        rate_hz=pulses.sum() / (right - left),
                        busy_fraction=seg_busy[j] / (right - left),
                        **stats.stats(),
                    )
                )
        del t, tot, idx
        if pulse_hist.sum() != n or file_waits.sum() != c[1]:
            raise ValueError("Pixel counts or gaps disagree with the raw diagnostic.")
        durations += pulse_hist
        waits += file_waits
        positive = np.maximum(wait_edges, 0.0) * 1e-9
        for name, rate in rates.items():
            if rate and n:
                curves.setdefault(name, np.zeros_like(waits, float))
                curves[name] += file_waits[wait_edges[:-1] >= 0].sum() * (
                    -np.diff(np.exp(-rate * positive))
                )
        acq.update(
            hits=n,
            exposure_s=dt,
            busy_s=busy[target] if known else None,
            busy_fraction=busy[target] / dt if known else None,
            short_gaps=int(c[2]),
            overlaps=int(c[3]),
            saturated=int(c[4]),
            gap_overflow=overflow,
            invalid_history=int(c[5]),
            saturated_history=int(history[0, target]),
            overlap_history=int(history[1, target]),
            eligible=eligible,
            rates_hz=rates,
            probabilities=_probabilities(rates, recovery, pulse_hist),
            tot_histogram=pulse_hist,
        )
    check_cancel(cancelled)
    n = int(totals[0])
    files = [a for a in audit if "hits" in a]
    complete = bool(files and all(a["exposure_s"] for a in files))
    # Never generalize a model over omitted pixels/files. Pool only complete estimates.
    pooled = {}
    for key in ("observed_reference", "supplied", "inferred_nonparalyzable"):
        supported = n and all(
            a["rates_hz"][key] is not None or (not a["hits"] and a["eligible"] and not a["timing_warnings"])
            for a in files
        )
        pooled[key] = (
            sum(a["hits"] * a["probabilities"][key] for a in files if a["hits"]) / n if supported else None
        )
        if not supported:
            curves.pop(key, None)
    return dict(
        schema="ifm.pixel_recovery",
        schema_version=1,
        **provenance(data, audit),
        settings=asdict(cfg),
        segment_s=segment_s,
        supplied_hz=supplied_hz,
        reference=SOURCE,
        pixel=pixel_info(x, y, target),
        roi=rois.metadata() if rois else None,
        hits=n,
        exposure_s=exposure if complete else None,
        raw_hz=n / exposure if complete else None,
        busy_fraction=busy_seconds / exposure if complete else None,
        short_gaps=int(totals[2]),
        overlaps=int(totals[3]),
        saturated=int(totals[4]),
        invalid_history=int(totals[5]),
        eligible_hits=eligible_hits,
        eligible_seconds=eligible_seconds,
        hit_coverage=eligible_hits / n if n else None,
        exposure_coverage=eligible_seconds / exposure if complete else None,
        gap_stats=all_gaps.stats(),
        tot_mean_ns=durations @ tot_ns / n if n else None,
        tot_median_ns=quantiles(tot_ns, durations)["p50"],
        recovery_mean_ns=durations @ recovery / n if n else None,
        recovery_median_ns=quantiles(recovery, durations)["p50"],
        probabilities=pooled,
        gap_edges_ns=gap_edges,
        gap_counts=hist,
        gap_overflow=int(totals[1] - hist.sum()),
        tot_ns=tot_ns,
        recovery_ns=recovery,
        pulse_counts=durations,
        segments=segments,
        wait_edges_ns=wait_edges,
        wait_counts=waits,
        exponential_counts=curves,
        recovery_edges_ns=recovery_edges,
        density_gap_edges_ns=density_edges,
        density=density,
        tot_vs_rate=rate_spectra([q["rate_hz"] for q in segments], np.array(segment_tot))
        if segments
        else None,
        notes=[
            "Physical hits, no energy cut. Half-open preview. Pre-cut history retained. "
            "Gap assigned to later hit. No gaps between acquisitions. Rounded native ticks "
            "for gap percentiles, density and waits. Original flags and display histogram unchanged.",
            "Busy fraction uses clipped interval union. Any saturated or overlapping history "
            "through the cut, or no live exposure, excludes that pixel/file. Any timing warning "
            "also disables inference. Observed rates are reference approximations.",
            "Per-hit Poisson prediction 1-exp(-rate × recovery), averaged over recorded ToTs "
            "and weighted by hit count across files. Inferred rate = hits / (exposure - busy). "
            "No pooling of partially supported estimates. Exponential curves use nonnegative "
            "wait counts per file, without censoring correction.",
            "Homogeneous independent triggers and nonparalyzable response assumed. "
            "Bunching, timing, charge sharing and readout effects can violate this model. "
            "Recorded gaps cannot establish absence of arrivals or a photon-loss fraction.",
        ],
    )
