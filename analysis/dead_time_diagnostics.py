"""Phase 6: read-only raw-pixel busy interval and inter-hit diagnostics.

Nominal model: Timepix3 ToT pulse + 475 ns (Poikela et al. JINST 9 C05013).
Neither pixel hits nor inferred lost hits are photon counts.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from numba import njit

from analysis.port_diagnostics import membership_map
from analysis.timing_diagnostics import APP_VERSION
from analysis.window_sensitivity import _signature
from core.t3p_reader import load_advacam_t3p, selected_acquisitions
from data_export.diagnostics_export import save_report as save_report

N = 131072
SOURCE = "https://doi.org/10.1088/1748-0221/9/05/C05013"


@dataclass(frozen=True)
class DeadTimeConfig:
    start_s: float
    end_s: float
    overhead_ns: float = 475.0
    tot_tick_ns: float = 25.0
    gap_bin_ns: float = 25.0
    gap_max_ns: float = 10000.0
    tolerance_ns: float = 3.125

    def edges(self):
        vals = tuple(asdict(self).values())
        if (
            not all(np.isfinite(v) for v in vals)
            or self.start_s >= self.end_s
            or min(self.overhead_ns, self.tot_tick_ns, self.gap_bin_ns, self.gap_max_ns) <= 0
            or self.tolerance_ns < 0
        ):
            raise ValueError(
                "Finite increasing time cuts, positive model/bin parameters, nonnegative tolerance required."
            )
        n = self.gap_max_ns / self.gap_bin_ns
        if not np.isfinite(n) or not 1 <= n <= 20000 or abs(n - round(n)) > 1e-8:
            raise ValueError("Gap range must contain 1–20000 complete bins.")
        return np.linspace(0, self.gap_max_ns, round(n) + 1)


@njit(cache=True, nogil=True)
def capture(
    t,
    tot,
    idx,
    lo,
    hi,
    overhead,
    tick,
    step,
    nb,
    tolerance,
    history=None,
    target=-1,
    edges=None,
    segment_busy=None,
):
    # Inputs chronological, local acquisition seconds. No state across files.
    counts = np.zeros(
        (6, N), np.int64
    )  # hits, gaps, short previous, overlap with union, saturated ToT, model-invalid history
    busy = np.zeros(N, np.float64)
    last = np.full(N, -np.inf)
    previous = np.zeros(N)
    end = np.full(N, -np.inf)
    hist = np.zeros(nb, np.int64)
    overflow = 0
    for j in range(len(t)):
        p = idx[j]
        if target >= 0 and p != target:
            continue
        a = t[j]
        duration = (overhead + tick * tot[j]) * 1e-9
        b = a + duration
        # Union of assumed busy intervals; includes pre-cut hits extending into cut.
        left = max(a, end[p], lo)
        right = min(b, hi)
        if right > left:
            busy[p] += right - left
            if edges is not None and segment_busy is not None:
                k = np.searchsorted(edges, left, side="right") - 1
                while k < len(segment_busy) and edges[k] < right:
                    segment_busy[k] += min(right, edges[k + 1]) - max(left, edges[k])
                    k += 1
        # Conservatively reject the loss model for an affected pixel if an
        # inconsistent or saturated pulse begins before the cut ends, even if
        # it starts before the cut. Its true busy duration is unknown.
        if a < hi and (tot[j] == 1023 or a + tolerance * 1e-9 < end[p]):
            counts[5, p] += 1
        if history is not None and a < hi:
            history[0, p] += int(tot[j] == 1023)
            history[1, p] += int(a + tolerance * 1e-9 < end[p])
        if lo <= a < hi:
            counts[0, p] += 1
            if tot[j] == 1023:
                counts[4, p] += 1
            if np.isfinite(last[p]):
                counts[1, p] += 1
                gap = (a - last[p]) * 1e9
                if 0 <= gap < nb * step:
                    hist[min(nb - 1, int(gap / step))] += 1
                elif gap == nb * step:
                    hist[nb - 1] += 1
                else:
                    overflow += 1
                if gap + tolerance < previous[p] * 1e9:
                    counts[2, p] += 1
                if a + tolerance * 1e-9 < end[p]:
                    counts[3, p] += 1
        last[p] = a
        previous[p] = duration
        end[p] = max(end[p], b)
    return counts, busy, hist, overflow


def detector_map(v):
    i = np.arange(N)
    q = i % 65536
    x = np.where(i < 65536, q // 256, 511 - q // 256)
    y = np.where(i < 65536, 255 - q % 256, q % 256)
    out = np.empty((256, 512), dtype=v.dtype)
    out[y, x] = v
    return out


def _state(nb):
    return dict(
        counts=np.zeros((6, N), np.int64),
        busy=np.zeros(N),
        hist=np.zeros(nb, np.int64),
        overflow=0,
        exposure=0.0,
        model_hits=np.zeros(N, np.int64),
        model_exposure=np.zeros(N),
        model_busy=np.zeros(N),
        lost=np.zeros(N),
        known_hits=np.zeros(N, np.int64),
        known_acquisitions=0,
    )


def _add(s, counts, busy, hist, overflow, exposure):
    s["counts"] += counts
    s["hist"] += hist
    s["overflow"] += int(overflow)
    if exposure is None or exposure <= 0:
        return
    s["known_acquisitions"] += 1
    s["exposure"] += exposure
    s["busy"] += busy
    s["known_hits"] += counts[0]
    # Model unavailable for a pixel/acquisition with incompatible gaps, saturation,
    # or no live time. Include zero-hit pixels for exposure-weighted summaries.
    good = (counts[5] == 0) & (busy < exposure)
    s["model_hits"][good] += counts[0, good]
    s["model_exposure"][good] += exposure
    s["model_busy"][good] += busy[good]
    s["lost"][good] += counts[0, good] * busy[good] / (exposure - busy[good])


def _pack(s, rois, maps=True):
    def summary(mask):
        c = s["counts"][:, mask].sum(axis=1)
        exp = s["exposure"]
        known = int(s["known_hits"][mask].sum())
        m = int(s["model_hits"][mask].sum())
        loss = float(s["lost"][mask].sum())
        live_exp = float(s["model_exposure"][mask].sum())
        n = int(np.count_nonzero(mask))
        return dict(
            pixels=n,
            hits=int(c[0]),
            same_pixel_gaps=int(c[1]),
            short_previous_gaps=int(c[2]),
            busy_overlap_hits=int(c[3]),
            saturated_tot_hits=int(c[4]),
            model_invalid_history_hits=int(c[5]),
            known_exposure_hits=known,
            exposure_s=exp or None,
            raw_hit_rate_hz=known / exp if exp else None,
            mean_busy_fraction=float(s["busy"][mask].sum()) / (exp * n) if exp and n else None,
            max_pixel_busy_fraction=float(s["busy"][mask].max()) / exp if exp and n else None,
            model_eligible_hits=m,
            model_coverage_fraction=m / known if known else None,
            model_eligible_pixel_seconds=live_exp,
            estimated_lost_pixel_hits=loss if live_exp > 0 else None,
            estimated_lost_fraction=loss / (m + loss) if m + loss else None,
        )

    result = summary(np.ones(N, bool))
    result.update(
        gap_histogram=s["hist"].tolist(),
        gap_overflow=s["overflow"],
        known_exposure_acquisitions=s["known_acquisitions"],
        ports=[],
    )
    if rois is not None:
        mm = membership_map(rois)
        i = np.arange(N)
        q = i % 65536
        x = np.where(i < 65536, q // 256, 511 - q // 256)
        y = np.where(i < 65536, 255 - q % 256, q % 256)
        bits = mm[y, x]
        for k, layout in enumerate(("out", "in")):
            for p, b in enumerate(rois.sets[k]):
                if b is not None:
                    result["ports"].append(
                        dict(layout=layout, port=p + 1, **summary((bits & (1 << (6 * k + p))) != 0))
                    )
    if maps:
        exp = s["exposure"]
        result["maps"] = {
            k: detector_map(v).tolist()
            for k, v in [
                ("hits", s["counts"][0]),
                ("busy_overlap_hits", s["counts"][3]),
                ("short_previous_gaps", s["counts"][2]),
                ("model_eligible_hits", s["model_hits"]),
            ]
        }
        result["maps"]["rate_hz"] = detector_map(s["known_hits"] / exp).tolist() if exp else None
        result["maps"]["busy_fraction"] = detector_map(s["busy"] / exp).tolist() if exp else None
        result["maps"]["estimated_lost_pixel_hits"] = detector_map(s["lost"]).tolist() if exp else None
        result["maps"]["model_eligible_pixel_seconds"] = (
            detector_map(s["model_exposure"]).tolist() if exp else None
        )
    return result


def check_cancel(cancelled):
    if cancelled and cancelled():
        raise InterruptedError("Raw diagnostics cancelled.")


def raw_files(data, cfg, acquisitions, progress, cancelled):
    """Common guarded reread. Consumers release each file before advancing."""
    check_cancel(cancelled)
    ids = tuple(range(len(data.t3p_files))) if acquisitions is None else tuple(sorted(set(acquisitions)))
    if not ids or any(i not in range(len(data.t3p_files)) for i in ids):
        raise ValueError("Invalid acquisition selection.")
    rows = selected_acquisitions(data.source_folder, data.t3p_files, timeline_mode=data.timeline_mode)
    if [str(Path(r["path"]).resolve()) for r in rows] != [str(Path(p).resolve()) for p in data.t3p_files]:
        raise ValueError("Acquisition order changed.")
    signatures = {}
    for i in ids:
        check_cancel(cancelled)
        row = rows[i]
        meta = data.acquisition_metadata[i]
        path = row["path"]
        sig = _signature(path)
        signatures[path] = sig
        duration = float(row["duration"]) if row["duration"] is not None else None
        offset = row["offset_s"]
        if (
            offset != meta["offset_s"]
            or duration != meta["configured_duration_s"]
            or row["fields"] != meta["metadata"]
            or sig[0] != meta["diagnostics"]["file_size_bytes"]
        ):
            raise ValueError(f"Acquisition metadata or file size changed: {Path(path).name}.")
        if progress:
            progress(f"Dead-time diagnostics: reading {Path(path).name}…")
        t, tot, idx, diag = load_advacam_t3p(path, duration, clip_to_duration=False)
        if diag["valid_pixel_records"] != meta["diagnostics"]["valid_pixel_records"]:
            raise ValueError("Raw record count changed.")
        bounds = [
            (0.0, duration if duration is not None else np.inf),
            (
                max(0.0, cfg.start_s - offset),
                min(duration if duration is not None else np.inf, cfg.end_s - offset),
            ),
        ]
        acq = dict(
            acquisition_index=i,
            filename=Path(path).name,
            configured_duration_s=duration,
            offset_s=offset,
            source_size_bytes=sig[0],
            source_mtime_ns=sig[1],
            raw_records=len(t),
            outside_configured_exposure=int(np.count_nonzero((t < 0) | (t >= duration)))
            if duration is not None
            else int(np.count_nonzero(t < 0)),
            timing_warnings=diag["warnings"],
            populations={},
        )
        check_cancel(cancelled)
        yield acq, bounds, t, tot, idx
        del t, tot, idx
    if (
        any(_signature(p) != s for p, s in signatures.items())
        or selected_acquisitions(data.source_folder, data.t3p_files, timeline_mode=data.timeline_mode)
        != rows
    ):
        raise ValueError("Input changed during dead-time analysis; report discarded.")


def provenance(data, audit):
    return dict(
        software_version=APP_VERSION,
        input_files=[str(data.t3p_files[a["acquisition_index"]]) for a in audit],
        calibration_sha256=data.calibration_sha256,
        charge_window_ns=data.charge_window_ns,
        maximum_span_ns=data.maximum_span_ns,
        threshold_fallback=data.skirt_threshold_fallback_applied,
        timeline_mode=data.timeline_mode,
        acquisitions=audit,
    )


def dead_time_report(data, cfg, rois=None, acquisitions=None, progress=None, *, spots=None, cancelled=None):
    edges = cfg.edges()
    nb = len(edges) - 1
    totals = [_state(nb), _state(nb)]
    audit = []
    if spots is not None:
        if rois is None:
            raise ValueError("Spot statistics require port ROIs.")
        from analysis.spot_stability import SpotAccumulator

        observer = SpotAccumulator(data, rois, cfg, spots, lambda: check_cancel(cancelled))
    for acq, bounds, t, tot, idx in raw_files(data, cfg, acquisitions, progress, cancelled):
        duration = acq["configured_duration_s"]
        for k, (lo, hi) in enumerate(bounds):
            check_cancel(cancelled)
            if progress:
                progress(f"{acq['filename']} · scanning " + ("preview" if k else "full exposure"))
            exposure = max(0.0, hi - lo) if duration is not None else None
            state = _state(nb)
            if hi > lo:
                history = np.zeros((2, N), np.int64) if spots is not None and k else None
                c, b, h, o = capture(
                    t,
                    tot,
                    idx,
                    lo,
                    hi,
                    cfg.overhead_ns,
                    cfg.tot_tick_ns,
                    cfg.gap_bin_ns,
                    nb,
                    cfg.tolerance_ns,
                    history,
                )
                if history is not None and exposure:
                    if progress:
                        progress(f"{acq['filename']} · measuring spot stability…")
                    observer.add(acq, lo, hi, t, tot, idx, c, b, history)
                _add(state, c, b, h, o, exposure)
                _add(totals[k], c, b, h, o, exposure)
            acq["populations"][("full", "time_cut")[k]] = _pack(state, rois, False)
            acq["populations"][("full", "time_cut")[k]]["local_start_s"] = lo
            acq["populations"][("full", "time_cut")[k]]["local_end_s"] = hi if np.isfinite(hi) else None
        audit.append(acq)
        del t, tot, idx
    check_cancel(cancelled)
    return dict(
        version=1,
        phase=6,
        settings=asdict(cfg),
        gap_edges_ns=edges.tolist(),
        **provenance(data, audit),
        roi=rois.metadata() if rois else None,
        reference=SOURCE,
        spots=observer.finish() if spots is not None else None,
        populations={name: _pack(s, rois) for name, s in zip(("full", "time_cut"), totals)},
        notes=[
            "Raw physical-pixel hits only, no energy filtering. Full population uses [0, configured duration); time-cut uses the intersection with [start,end). Unknown duration: counts/gaps only; no rates or busy estimates. Pre-cut hits contribute busy intervals and preceding gaps. No carry across acquisition boundaries.",
            "Busy interval model: [ToA, ToA + ToT*clock + overhead). Union clipped to exposure; assumes initially live pixels and recorded hits only. Timing tolerance applies to flags, not interval length. Overlap flags and saturated ToT before the selected interval ends (including pre-cut history) suppress loss estimates for that pixel/acquisition. Loss maps represent only eligible exposure; consult the eligibility map.",
            "Lost pixel-hit proxy = n*f/(1-f), where f is modeled busy fraction; stationary independent Poisson would-be pixel triggers and nonparalyzable response assumed. Sum per pixel and acquisition; coverage reported. Not lost incident photons or a correction. Zero modeled loss is not evidence of unit efficiency.",
            "Synchrotron bunching, charge sharing, time walk, incomplete pulses, readout congestion, threshold effects and unknown prior busy state can invalidate estimates. Hardware clock/overhead adjustable and not independently verified for this setup.",
            "No historical raw checksum exists; metadata/size and stability checked, not original raw identity. No calibration, reconstruction or HDF5 changes.",
        ],
    )
