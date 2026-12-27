"""Detector loading before calibration and clustering, in [y, x] map order."""

from dataclasses import dataclass

import numpy as np

from analysis.dead_time_diagnostics import N, DeadTimeConfig, check_cancel, detector_map, raw_files
from analysis.spatial_spectra import CHUNK


@dataclass(frozen=True)
class RawImage:
    counts: np.ndarray
    exposure_s: float | None
    rate_unavailable: str = ""

    @property
    def rate_hz(self):
        return None if self.rate_unavailable else self.counts / self.exposure_s


def _image(counts, gates):
    """Use only active intersections. Never divide a mixed population by partial exposure."""
    exposure = 0.0
    warnings = []
    for acq, lo, hi in gates:
        if hi <= lo:
            continue
        if acq["configured_duration_s"] is None:
            return RawImage(counts, None, f"{acq['filename']} has no configured duration.")
        exposure += hi - lo
        warnings.extend(f"{acq['filename']} · {w}" for w in acq["timing_warnings"])
    if not np.isfinite(exposure) or exposure <= 0:
        return RawImage(counts, None, "No positive active exposure in this interval.")
    return RawImage(counts, exposure, " ".join(warnings))


def matching_image(data, start_s, end_s, acquisitions, report):
    """Reuse only the current reconstruction's matching Dead Time preview map."""
    if not report or report["timeline_mode"] != data.timeline_mode:
        return None
    settings = report["settings"]
    if (settings["start_s"], settings["end_s"]) != (start_s, end_s):
        return None
    ids = tuple(range(len(data.t3p_files))) if acquisitions is None else tuple(sorted(set(acquisitions)))
    if tuple(a["acquisition_index"] for a in report["acquisitions"]) != ids:
        return None
    if report["input_files"] != [str(data.t3p_files[i]) for i in ids]:
        return None
    gates = []
    for a in report["acquisitions"]:
        meta = data.acquisition_metadata[a["acquisition_index"]]
        if any(a[k] != meta[k] for k in ("offset_s", "configured_duration_s")):
            return None
        gate = a["populations"]["time_cut"]
        gates.append((a, gate["local_start_s"], gate["local_end_s"]))
    counts = np.asarray(report["populations"]["time_cut"]["maps"]["hits"], dtype=np.int64)
    return _image(counts, gates)


def raw_detector_image(data, start_s, end_s, acquisitions=None, progress=None, cancelled=None):
    """Count original matrix indices in the same half-open gates as Dead Time."""
    if not np.isfinite([start_s, end_s]).all() or start_s >= end_s:
        raise ValueError("Choose a finite increasing image interval.")
    cfg = DeadTimeConfig(start_s, end_s)
    counts = np.zeros(N, np.int64)
    gates = []
    for acq, bounds, times, tot, ids in raw_files(data, cfg, acquisitions, None, cancelled):
        lo, hi = bounds[1]
        gates.append((acq, lo, hi))
        first, stop = np.searchsorted(times, (lo, hi))
        for pos in range(first, stop, CHUNK):
            check_cancel(cancelled)
            last = min(pos + CHUNK, stop)
            counts += np.bincount(ids[pos:last], minlength=N)
            if progress:
                progress(f"{acq['filename']} · counted {last - first:,}/{stop - first:,} raw hits")
        # Release views before the shared reader loads and sorts the next file.
        del times, tot, ids
    check_cancel(cancelled)
    return _image(detector_map(counts), gates)
