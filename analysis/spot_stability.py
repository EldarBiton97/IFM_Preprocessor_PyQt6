"""Segmented physical hit loading and distinct representative-photon statistics."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from numba import njit

from analysis.counting_models import segment_edges
from analysis.dead_time_diagnostics import N, detector_map
from analysis.histograms import photon_energy_mask, validate_energy_bounds
from analysis.pair_timing import POPULATIONS, _photon_slices
from analysis.port_diagnostics import SETS
from analysis.spatial_spectra import CHUNK
from analysis.timing_diagnostics import APP_VERSION


@dataclass(frozen=True)
class SpotConfig:
    energy_min_keV: float
    energy_max_keV: float
    layout: int = 0
    margin: int = 0
    segment_s: float = 10.0
    population: str = "selected"

    def validate(self):
        validate_energy_bounds(self.energy_min_keV, self.energy_max_keV)
        if (
            self.layout not in (0, 1)
            or self.population not in ("all", "valid", "selected")
            or self.margin not in range(33)
            or not np.isfinite(self.segment_s)
            or self.segment_s < 0
        ):
            raise ValueError("Choose a layout, 0–32 pixels of padding and nonnegative segment seconds.")


def pixel_info(x, y, matrix_id):
    return dict(
        x=int(x),
        y=int(y),
        chip=int(matrix_id) // 65536,
        chip_local_index=int(matrix_id) % 65536,
        matrix_index=int(matrix_id),
    )


def hottest(counts):
    """Flag close contests. The gap / Poisson SD is a screening heuristic only."""
    i = int(np.argmax(counts))
    first = int(counts[i])
    if not first:
        return None, True
    second = int(np.partition(counts, -2)[-2]) if len(counts) > 1 else 0
    return i, first - second <= 2 * np.sqrt(first + second)


def stability(raw, photons, xy, timeline):
    """Counts are segment × pixel, ordered by global y then x within a box."""
    pooled = raw.sum(axis=0)
    peak, uncertain = hottest(pooled)
    frequency = np.zeros(len(xy), np.int64)
    rows = []
    for (acq, a, b), counts, events in zip(timeline, raw, photons):
        winner, weak = hottest(counts)
        total = int(counts.sum())
        dt = b - a
        if winner is not None:
            frequency[winner] += 1
        fractions = counts / total if total else None
        rows.append(
            dict(
                acquisition_index=acq,
                start_s=a,
                end_s=b,
                raw_hits=total,
                raw_hz=total / dt,
                photons=int(events.sum()),
                photon_hz=int(events.sum()) / dt,
                pixel_hits=counts,
                pixel_photons=events,
                fractions=fractions,
                hottest_index=winner,
                uncertain=bool(weak),
                hottest_xy=xy[winner] if total else None,
                hottest_hz=counts[winner] / dt if total else None,
                global_hz=counts[peak] / dt if peak is not None else None,
                centroid_xy=counts @ xy / total if total else None,
            )
        )
    return peak, bool(uncertain), frequency, rows


@njit(cache=True, nogil=True)
def _raw_bins(ids, tot, lookup, counts, spectra, memberships):
    for i in range(len(ids)):
        p = lookup[ids[i]]
        if p >= 0:
            counts[p] += 1
            bits = memberships[p]
            k = 0
            while bits:
                if bits & 1:
                    spectra[k, int(tot[i]) // 16] += 1
                bits >>= 1
                k += 1


@njit(cache=True, nogil=True)
def _photon_bins(pixels, sizes, energies, valid, counts, spectra, memberships):
    for i in range(len(pixels)):
        p = pixels[i]
        counts[p] += 1
        bits = memberships[p]
        k = 0
        while bits:
            if bits & 1:
                spectra[k, min(10, sizes[i]) - 1] += 1
                if valid[i]:
                    e = energies[i]
                    # Columns 10, 11..70, 71 hold <0, [0,60), >=60 keV.
                    spectra[k, 10 if e < 0 else 71 if e >= 60 else 11 + int(e)] += 1
            bits >>= 1
            k += 1


def rate_spectra(rates, spectra):
    """Aggregate segment histograms into equal-width observed rate classes."""
    edges = np.histogram_bin_edges(rates, bins=10 if max(rates) > min(rates) else 1)
    bins = np.searchsorted(edges[1:-1], rates, side="right")
    groups = np.zeros((len(edges) - 1, spectra.shape[1]), np.int64)
    np.add.at(groups, bins, spectra)
    return dict(rate_edges_hz=edges, segments=np.bincount(bins, minlength=len(groups)), counts=groups)


class SpotAccumulator:
    def __init__(self, data, rois, cfg, spots, check):
        spots.validate()
        self.data, self.spots, self.check = data, spots, check
        self.slices = _photon_slices(data, cfg, check)
        self.boxes = {}
        grid = detector_map(np.arange(N))
        bits = np.zeros((256, 512), np.int32)
        for p, bounds in enumerate(rois.sets[spots.layout], 1):
            if bounds is None:
                continue
            x, u, y, v = bounds
            for m in dict.fromkeys((0, spots.margin)):
                box = (max(0, x - m), min(512, u + m), max(0, y - m), min(256, v + m))
                x0, x1, y0, y1 = box
                bits[y0:y1, x0:x1] |= 1 << len(self.boxes)
                self.boxes[f"P{p}" + (f" +{m}" if m else "")] = box
        if not self.boxes:
            raise ValueError("No ports defined in this layout.")
        self.members = bits[bits != 0]
        self.ids = grid[bits != 0]
        self.lookup = np.full(N, -1, np.int32)
        self.lookup[self.ids] = np.arange(len(self.ids))
        self.photon_lookup = self.lookup[grid]
        self.timeline, self.raw, self.photons, self.spectra, self.files = [], [], [], [], []

    def add(self, acq, lo, hi, times, tot, ids, c, busy, history):
        i = acq["acquisition_index"]
        offset = acq["offset_s"]
        edges = segment_edges(lo, hi, self.spots.segment_s, 5000)
        n = len(edges) - 1
        if (len(self.timeline) + n) * (len(self.ids) + 136 * len(self.boxes)) > 8_000_000:
            raise ValueError("Too many spot histogram cells. Increase segment length or reduce padding.")
        raw = np.zeros((n, len(self.ids)), np.int64)
        photons = np.zeros_like(raw)
        spectra = np.zeros((n, len(self.boxes), 136), np.int64)
        _, span = self.slices[i]
        photon_bounds = np.searchsorted(self.data.toa_s[span], edges + offset) + span.start
        bounds = np.searchsorted(times, edges)
        for j in range(n):
            self.check()
            self.timeline.append((i, edges[j] + offset, edges[j + 1] + offset))
            for first in range(bounds[j], bounds[j + 1], CHUNK):
                self.check()
                sl = slice(first, min(bounds[j + 1], first + CHUNK))
                _raw_bins(ids[sl], tot[sl], self.lookup, raw[j], spectra[j, :, 72:], self.members)
            for first in range(photon_bounds[j], photon_bounds[j + 1], CHUNK):
                self.check()
                sl = slice(first, min(photon_bounds[j + 1], first + CHUNK))
                self._photons(sl, photons[j], spectra[j])
        if not np.array_equal(raw.sum(axis=0), c[0, self.ids]):
            raise ValueError("Segmented hit counts disagree with the original raw map.")
        self.raw.append(raw)
        self.photons.append(photons)
        self.spectra.append(spectra)
        self.files.append((i, hi - lo, c[:, self.ids], busy[self.ids], history[:, self.ids]))

    def _photons(self, sl, counts, spectra):
        d, s = self.data, self.spots
        p = self.photon_lookup[d.y[sl].astype(np.int32), d.x[sl].astype(np.int32)]
        e, bad = d.energy_keV[sl], d.bad_energy_pixels[sl]
        mask = p >= 0
        valid = np.isfinite(e) & (bad == 0)
        if s.population == "valid":
            mask &= valid
        if s.population == "selected":
            mask &= photon_energy_mask(e, bad, s.energy_min_keV, s.energy_max_keV)
        _photon_bins(p[mask], d.cluster_size[sl][mask], e[mask], valid[mask], counts, spectra, self.members)

    def finish(self):
        result = dict(
            settings=asdict(self.spots),
            layout=SETS[self.spots.layout],
            photon_population=POPULATIONS[self.spots.population],
            regions={},
            selection="Half-open preview intersected with each known exposure. "
            "All physical raw hits vs representative reconstructed photons.",
            caution="Observed peak need not be true peak. First y,x wins ties. "
            "Uncertain if empty or lead ≤ 2 sqrt(top two counts summed). "
            "Heuristic only. Rate strata use the recorded ROI raw rate, not incident flux.",
        )
        if not self.timeline:
            result["unavailable"] = "No known positive exposure in preview."
            return result
        raw, photons, hist = map(np.concatenate, (self.raw, self.photons, self.spectra))
        exposure = sum(f[1] for f in self.files)
        for k, (name, box) in enumerate(self.boxes.items()):
            self.check()
            x, u, y, v = box
            xy = np.array([(a, b) for b in range(y, v) for a in range(x, u)])
            indices = self.photon_lookup[xy[:, 1], xy[:, 0]]
            hits, events = raw[:, indices], photons[:, indices]
            peak, weak, freq, rows = stability(hits, events, xy, self.timeline)
            rates = hits.sum(axis=0) / exposure
            total = int(hits.sum())
            pixels = []
            excluded = dict(
                saturation_only=0, overlap_only=0, both=0, no_live_time_only=0, pre_cut_flags_only=0
            )
            for j, (pos, (a, b)) in enumerate(zip(indices, xy)):
                audit = []
                for i, dt, counts, busy, history in self.files:
                    c = counts[:, pos]
                    ok = bool(c[5] == 0 and busy[pos] < dt)
                    if not ok:
                        saturated, overlap = history[:, pos] > 0
                        if saturated and overlap:
                            reason = "both"
                        elif saturated:
                            reason = "saturation_only"
                        elif overlap:
                            reason = "overlap_only"
                        else:
                            reason = "no_live_time_only"
                        excluded[reason] += int(c[0])
                        if c[5] and not c[3] and not c[4] and busy[pos] < dt:
                            excluded["pre_cut_flags_only"] += int(c[0])
                    audit.append(
                        dict(
                            acquisition_index=i,
                            hits=int(c[0]),
                            exposure_s=dt,
                            busy_s=busy[pos],
                            eligible=ok,
                            invalid_history=int(c[5]),
                            saturated_history=int(history[0, pos]),
                            overlap_history=int(history[1, pos]),
                            saturated_in_cut=int(c[4]),
                            overlaps_in_cut=int(c[3]),
                        )
                    )
                n = int(hits[:, j].sum())
                eligible = sum(r["hits"] for r in audit if r["eligible"])
                pixels.append(
                    dict(
                        **pixel_info(a, b, self.ids[pos]),
                        hits=n,
                        raw_hz=rates[j],
                        fraction=n / total if total else None,
                        hottest_segments=int(freq[j]),
                        photons=int(events[:, j].sum()),
                        photon_hz=events[:, j].sum() / exposure,
                        busy_fraction=sum(r["busy_s"] for r in audit) / exposure,
                        eligible_hits=eligible,
                        coverage=eligible / n if n else None,
                        audit=audit,
                    )
                )
            distributions = rate_spectra([r["raw_hz"] for r in rows], hist[:, k])
            groups = distributions.pop("counts")
            distributions.update(
                cluster_size_1_to_10plus=groups[:, :10],
                valid_energy_underflow_1keV_overflow=groups[:, 10:72],
                tot_groups_of_16_ticks=groups[:, 72:],
            )
            result["regions"][name] = dict(
                bounds=box,
                exposure_s=exposure,
                hits=total,
                raw_hz=total / exposure,
                photons=int(events.sum()),
                photon_hz=events.sum() / exposure,
                mean_hz=rates.mean(),
                median_hz=np.median(rates),
                maximum_hz=rates.max(),
                hottest_index=peak,
                uncertain=weak,
                pixels=pixels,
                segments=rows,
                coverage=sum(p["eligible_hits"] for p in pixels) / total if total else None,
                excluded_hits=excluded,
                rate_spectra=distributions,
            )
        return result


def comparison_input(report, source):
    if report.get("phase") != 6 or not (report.get("spots") or {}).get("regions"):
        raise ValueError("Choose a Dead Time JSON containing calculated spot statistics.")
    spots = report["spots"]
    maps = report["populations"]["time_cut"]["maps"]
    if any(
        np.shape(maps[k]) != (256, 512) for k in ("rate_hz", "hits", "busy_fraction", "model_eligible_hits")
    ):
        raise ValueError("Incomplete raw maps in comparison report.")
    for r in spots["regions"].values():
        if r["hottest_index"] is not None:
            p = r["pixels"][r["hottest_index"]]
            if not (
                type(p["x"]) is int and type(p["y"]) is int and 0 <= p["x"] < 512 and 0 <= p["y"] < 256
            ):
                raise ValueError("Invalid peak pixel in comparison report.")
    return dict(
        source=str(source),
        software_version=report["software_version"],
        calibration_sha256=report["calibration_sha256"],
        roi=report["roi"],
        charge_window_ns=report["charge_window_ns"],
        maximum_span_ns=report["maximum_span_ns"],
        timeline_mode=report["timeline_mode"],
        layout=spots["layout"],
        settings=report["settings"],
        spot_settings=spots["settings"],
        files=report["input_files"],
        exposure_s=report["populations"]["time_cut"]["exposure_s"],
        timing_warnings=[w for a in report["acquisitions"] for w in a["timing_warnings"]],
        regions={
            name: dict(
                bounds=r["bounds"],
                raw_hz=r["raw_hz"],
                photon_hz=r["photon_hz"],
                uncertain=r["uncertain"],
                hottest=(r["pixels"][r["hottest_index"]] if r["hottest_index"] is not None else None),
            )
            for name, r in spots["regions"].items()
        },
        maps={k: np.asarray(maps[k]) for k in ("rate_hz", "hits", "busy_fraction", "model_eligible_hits")},
    )


def load_comparison(path):
    with Path(path).open(encoding="utf-8") as f:
        return comparison_input(json.load(f), path)


def compare_spots(first, second, name):
    """Evaluate both winners on both complete physical maps, even outside the other ROI."""
    results = []
    coords = []
    for report in (first, second):
        region = report["regions"][name]
        winner = region["hottest"]
        coords.append((winner["x"], winner["y"]) if winner else None)
        results.append(
            dict(
                **{k: v for k, v in report.items() if k not in ("maps", "regions")},
                region=region,
                pixels=[],
            )
        )
    for report, result in zip((first, second), results):
        for x, y in dict.fromkeys(p for p in coords if p is not None):
            values = {k: v[y, x].item() for k, v in report["maps"].items()}
            result["pixels"].append(dict(x=x, y=y, **values))
    return dict(
        schema="ifm.spot_comparison",
        schema_version=1,
        software_version=APP_VERSION,
        caution="Observed peak identities only. Verify exposures, layouts and model parameters.",
        region=name,
        same_pixel=coords[0] == coords[1] if all(coords) else None,
        measurements=results,
    )
