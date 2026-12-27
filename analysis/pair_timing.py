"""Read-only raw adjacent-hit and reconstructed photon-pair diagnostics."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from analysis.histograms import (SENSOR_WIDTH as WIDTH, SENSOR_HEIGHT as HEIGHT,
                                 photon_energy_mask, selected_bounds, validate_energy_bounds)
from analysis.pair_histograms import (CATEGORIES, C, D, F, TICK_NS, PairCounter,
                                      raw_pixel_lookup, rate_products, tick_exposure)
from analysis.port_correlation import CrossPorts, PortBins, OUTPUTS, describe_cross
from analysis.port_diagnostics import SETS, membership_map
from analysis.spatial_spectra import CHUNK, MAX_REGIONS, Region, union_region
from analysis.timing_diagnostics import APP_VERSION, NEIGHBOR_DT_MAX_NS
from analysis.window_sensitivity import _signature
from core.t3p_reader import load_advacam_t3p, selected_acquisitions

DETECTOR = Region("Entire detector", ((0, WIDTH, 0, HEIGHT),))
POPULATIONS = {
    "raw": "Raw physical hits before clustering, no energy cut",
    "all": "All reconstructed clusters, including invalid energies",
    "valid": "Finite energy and no unresolved pixels, no energy range",
    "selected": "Finite energy, no unresolved pixels and inclusive preview energy range",
}
CLASSIFICATION = (
    "A same representative pixel. B distinct eight-neighbors on one chip. "
    "C distinct pixels in one defined port excluding B. A/B/C are disjoint. "
    "D two different defined ports on one chip. E different chips. "
    "F one P2 and one P5 in either order. G all pairs. D and E are disjoint. "
    "B may overlap D, C may overlap E for a straddling port, F overlaps D or E. "
    "A–F need not cover G. Pixels outside ports can contribute to A/B/E/G."
)
RAW_WARNING = (
    "Raw neighbors mix charge sharing, accidental pairs, time walk and other detector "
    "or source timing effects. The global knee is not a port-specific recommendation."
)
PHOTON_WARNING = (
    "Cross-chip synchronization is not independently verified here. "
    "Bunch structure, flux changes, detector losses and clustering can all affect "
    "observed/Poisson. This is neither an efficiency correction nor an incident correlation."
)


@dataclass(frozen=True)
class PairConfig:
    start_s: float
    end_s: float
    energy_min_keV: float
    energy_max_keV: float
    population: str = "selected"
    bin_ns: float = TICK_NS
    maximum_ns: float = 1000.
    layout: int = 0
    boundary: str = "both"
    acquisition: int | None = None

    def edges(self):
        validate_energy_bounds(self.energy_min_keV, self.energy_max_keV)
        if not np.isfinite([self.start_s, self.end_s]).all() or self.end_s <= self.start_s:
            raise ValueError("Choose a finite increasing time interval.")
        if self.layout not in (0, 1) or self.population not in POPULATIONS:
            raise ValueError("Choose a population and an Object Out or Object In layout.")
        if self.boundary not in ("both", "either") or (
                self.population != "raw" and self.boundary != "both"):
            raise ValueError("Only raw pairs allow either endpoint inside.")
        if (not np.isfinite([self.bin_ns, self.maximum_ns]).all()
                or not 0 < self.bin_ns <= self.maximum_ns <= 1_000_000
                or self.maximum_ns / self.bin_ns > 20_000):
            raise ValueError("Use 1–20,000 bins, positive width and a maximum up to 1 ms.")
        # Allow a shortened last bin, including at 20 µs with native spacing.
        edges = np.arange(int(np.ceil(self.maximum_ns / self.bin_ns))) * self.bin_ns
        return np.append(edges[edges < self.maximum_ns], self.maximum_ns)


def _layout(rois, layout):
    ports = np.zeros(WIDTH * HEIGHT, np.int8)
    if rois is not None:
        bits = membership_map(rois).ravel() >> (6 * layout)
        for p in range(6):
            ports[(bits & (1 << p)) != 0] = p + 1
    defined = set(np.unique(ports)) - {0}
    unavailable = {}
    if not defined:
        unavailable[C] = "No defined port"
    if len(defined) < 2:
        unavailable[D] = "Need two defined ports"
    if not {2, 5} <= defined:
        unavailable[F] = "Need both P2 and P5"
    return ports, unavailable


def _raw_sources(data):
    rows = selected_acquisitions(data.source_folder, data.t3p_files, timeline_mode=data.timeline_mode)
    if [r["path"] for r in rows] != [str(Path(p).resolve()) for p in data.t3p_files]:
        raise ValueError("Acquisition order changed.")
    return rows


def _raw_block(data, i, row, audit, cfg):
    """Use exactly the production reader, clipping mode and file offset."""
    meta = data.acquisition_metadata[i]
    path = row["path"]
    duration = float(row["duration"]) if row["duration"] is not None else None
    if (row["fields"] != meta["metadata"] or duration != audit["configured_duration_s"]
            or row["offset_s"] != audit["offset_s"]
            or audit["source_size_bytes"] != meta["diagnostics"]["file_size_bytes"]):
        raise ValueError(f"Acquisition metadata or file size changed for {path}.")
    times, tot, ids, diag = load_advacam_t3p(path, duration, clip_to_duration=data.timeline_mode == "contiguous")
    del tot
    if any(diag[k] != meta["diagnostics"][k] for k in ("valid_pixel_records", "clipped_tail_records")):
        raise ValueError("Raw record or clipped hit count changed.")
    audit.update(input_count=len(times), timing_warnings=diag["warnings"])
    # Compare aligned times without allocating an offset array for the file.
    def bound(value, right):
        lo, hi = 0, len(times)
        while lo < hi:
            mid = (lo + hi) // 2
            t = times[mid] + row["offset_s"]
            if t < value or (right and t == value):
                lo = mid + 1
            else:
                hi = mid
        return lo
    sl = slice(bound(cfg.start_s, False), bound(cfg.end_s, True))
    return times[sl], ids[sl]


def _photon_slices(data, cfg, check):
    """Production acquisitions never overlap and stable sorting preserves file order."""
    labels = data.acquisition_index
    if labels is None or len(labels) != len(data.toa_s):
        raise ValueError("Reconstructed acquisition labels required.")
    for first in range(0, len(labels), CHUNK):
        check()
        block = labels[first:first + CHUNK + 1]
        if (block[0] < 0 or block[-1] >= len(data.t3p_files)
                or np.any(block[1:] < block[:-1])):
            raise ValueError("Expected ordered, non-overlapping acquisition labels.")
    lo, hi = selected_bounds(data, cfg.start_s, cfg.end_s)
    # Scalar search values of the labels' dtype avoid casting the entire array.
    bounds = np.searchsorted(labels, np.arange(len(data.t3p_files) + 1, dtype=labels.dtype))
    return [(int(b - a), slice(max(lo, int(a)), min(hi, int(b))))
            for a, b in zip(bounds[:-1], bounds[1:])]


def _photon_chunk(data, sl, cfg, masks, audit):
    x, y = data.x[sl], data.y[sl]
    if (np.any((x < 0) | (x >= WIDTH) | (y < 0) | (y >= HEIGHT))
            or np.any(x != np.floor(x)) or np.any(y != np.floor(y))
            or np.any(data.chip_id[sl] != x // 256)):
        raise ValueError("Invalid reconstructed representative pixel or chip.")
    pixels = y.astype(np.int32) * WIDTH + x.astype(np.int32)
    inside = masks[pixels] != 0
    e, bad = data.energy_keV[sl], data.bad_energy_pixels[sl]
    valid = np.isfinite(e) & (bad == 0)
    selected = photon_energy_mask(e, bad, cfg.energy_min_keV, cfg.energy_max_keV)
    audit["in_region_before_energy"] += int(inside.sum())
    audit["invalid_in_region"] += int((inside & ~valid).sum())
    audit["valid_outside_energy_range"] += int((inside & valid & ~selected).sum())
    if cfg.population == "valid":
        inside &= valid
    elif cfg.population == "selected":
        inside &= selected
    return data.toa_s[sl][inside], pixels[inside]


def _audit(data, i, cfg):
    meta = data.acquisition_metadata[i] if i < len(data.acquisition_metadata) else {}
    duration = meta.get("configured_duration_s")
    starts = data.active_window_starts_s
    offset = float(starts[i]) if i < len(starts) else meta.get("offset_s")
    exposure = None
    if duration is not None and np.isfinite(duration) and duration > 0:
        if offset is not None:
            exposure = max(0., min(cfg.end_s, offset + duration) - max(cfg.start_s, offset))
    else:
        duration = None
    audit = dict(acquisition_index=i, filename=Path(data.t3p_files[i]).name,
                 offset_s=offset, configured_duration_s=duration, selected_exposure_s=exposure,
                 timing_warnings=meta.get("diagnostics", {}).get("warnings", []))
    if cfg.population != "raw":
        audit.update(in_region_before_energy=0, invalid_in_region=0, valid_outside_energy_range=0)
    return audit


def _population_counts(counts, masks, regions, ports, raw, audit, outside):
    exposure = audit["selected_exposure_s"]
    reason = None
    if exposure is None:
        reason = "Configured duration or active start unavailable."
    elif outside:
        reason = "Time-selected events outside configured exposure."
    elif exposure <= 0 and counts.sum():
        reason = "Events at a selection boundary with zero exposure."
    audit["rate_unavailable_reason"] = reason

    def stats(n):
        return dict(count=int(n), rate_hz=int(n) / exposure if exposure and not reason else None)

    audit["regions"] = {
        region.name: stats(counts[(masks & (1 << r)) != 0].sum())
        for r, region in enumerate(regions)
    }
    if not raw:
        audit["selected_by_port"] = {
            str(p): stats(counts[ports == p].sum()) for p in range(1, 7) if np.any(ports == p)
        }


def _series(name, counts, ties, edges, expected, reason=None):
    total = int(counts.sum())
    density = counts / total / np.diff(edges) if total else None
    ratio = None
    if expected is not None:
        # JSON null (CSV empty) wherever the ratio has no denominator.
        ratio = np.divide(counts, expected, out=np.zeros_like(expected), where=expected > 0).astype(object)
        ratio[expected <= 0] = None
    return dict(name=name, unavailable_reason=reason, measured=None if reason else counts,
                zero_delay_pairs=None if reason else int(ties), density_per_ns=density,
                expected=expected, observed_over_expected=ratio)


def pair_report(data, cfg, regions=(DETECTOR,), rois=None, progress=None, cancelled=None,
                cross: CrossPorts | None = None):
    """Accumulate raw comparison regions or photon categories in a single union."""
    edges = cfg.edges()
    raw = cfg.population == "raw"
    if cross:
        edges = cross.edges(cfg)
        chosen = (cross.reference, cross.comparison)
        if rois is None or any(rois.sets[cfg.layout][p-1] is None for p in chosen):
            raise ValueError("Load an ROI file defining both chosen ports.")
        regions = tuple(Region(f"P{p}", (rois.sets[cfg.layout][p-1],)) for p in chosen)
    if not 1 <= len(regions) <= MAX_REGIONS or len({r.name for r in regions}) != len(regions):
        raise ValueError(f"Choose 1–{MAX_REGIONS} uniquely named regions.")
    if not raw and not cross and len(regions) > 1:
        regions = (union_region(" ∪ ".join(r.name for r in regions), regions),)
    masks = np.zeros(WIDTH * HEIGHT, np.uint32)
    for r, region in enumerate(regions):
        masks[region.mask().ravel()] |= 1 << r
    ports, unavailable = _layout(rois, cfg.layout)
    names = [r.name for r in regions] if raw else CATEGORIES
    if cross:
        names = [f"P{cross.reference} → P{cross.comparison}"]
        unavailable = {}
        have_outputs = all(rois.sets[cfg.layout][p-1] is not None for p in OUTPUTS)
        # Include all defined ports for the independent output-ratio check.
        selection_masks = ports
    else:
        selection_masks = masks
    hist = np.zeros((len(names), len(edges) - 1), np.int64)
    ties = np.zeros(len(names), np.int64)
    expected = np.zeros_like(hist, dtype=float)
    ids = range(len(data.t3p_files)) if cfg.acquisition is None else (cfg.acquisition,)
    if not ids or any(i not in range(len(data.t3p_files)) for i in ids):
        raise ValueError("Invalid acquisition selection.")
    progress = progress or (lambda message: None)

    def check():
        if cancelled and cancelled():
            raise InterruptedError("Pair calculation cancelled.")

    check()
    if raw:
        rows = _raw_sources(data)
        signatures = {rows[i]["path"]: _signature(rows[i]["path"]) for i in ids}
        lookup = raw_pixel_lookup()
    else:
        slices = _photon_slices(data, cfg, check)
    acquisitions = []
    warnings = [RAW_WARNING if raw else PHOTON_WARNING,
                "A ToA tick is not proof of physical two-photon resolution."]
    for i in ids:
        check()
        audit = _audit(data, i, cfg)
        acquisitions.append(audit)
        label = audit["filename"]
        progress(f"{label} · " + ("Reading and sorting raw hits…" if raw else "Selecting photons…"))
        if raw:
            size, modified = signatures[rows[i]["path"]]
            audit.update(source_size_bytes=size, source_mtime_ns=modified)
            times, raw_ids = _raw_block(data, i, rows[i], audit, cfg)
            origin = 0.
        else:
            audit["input_count"], span = slices[i]
            times = data.toa_s[span]
            origin = audit["offset_s"]
        audit["in_time_cut"] = len(times)
        duration = audit["configured_duration_s"]
        outside = False
        counts = np.zeros(WIDTH * HEIGHT, np.int64)
        options = {}
        if cross:
            bins = PortBins(cross, audit, cfg.start_s)
            options = dict(reference=cross.reference, window=cross.window_ns,
                           origin=origin or 0., gate_start=bins.origin)
        counter = PairCounter(edges, ports, masks, raw, cfg.boundary == "either", hist, ties, **options)
        for start in range(0, len(times), CHUNK):
            check()
            stop = min(start + CHUNK, len(times))
            if raw:
                t = times[start:stop]
                pixels = lookup[raw_ids[start:stop]]
            else:
                sl = slice(span.start + start, span.start + stop)
                t, pixels = _photon_chunk(data, sl, cfg, selection_masks, audit)
            if cross:
                labels = ports[pixels]
                bins.feed(t, labels)
                keep = (labels == cross.reference) | (labels == cross.comparison)
                t, pixels = t[keep], pixels[keep]
            # A wall-clock tail excluded by the photon selection cannot
            # invalidate the rates for the selected photon population.
            if len(t) and duration is not None and origin is not None:
                if t[0] < origin or t[-1] > origin + duration:
                    outside = True
            counts += np.bincount(pixels, minlength=len(counts))
            counter.feed(t, pixels, check)
            progress(f"{label} · scanned {stop:,}/{len(times):,} " + ("hits" if raw else "photons"))
            del t, pixels
        _population_counts(counts, masks, regions, ports, raw, audit, outside)
        exposure = audit["selected_exposure_s"]
        if cross:
            audit["selected_by_port"] = {str(p):audit["selected_by_port"][str(p)] for p in chosen}
            expected[0] += bins.finish(audit, edges, counter, have_outputs)
        elif not raw and exposure and not audit["rate_unavailable_reason"]:
            products = rate_products(counts, ports, exposure)
            audit["ordered_rate_products_hz2"] = {
                name: float(products[k]) for k, name in enumerate(names) if k not in unavailable
            }
            expected += products[:, None] * tick_exposure(edges, exposure)
        if raw:
            del raw_ids
        del times, counter

    check()
    if raw:
        if any(_signature(p) != s for p, s in signatures.items()) or _raw_sources(data) != rows:
            raise ValueError("Input changed during the raw pair analysis.")
        warnings.append("No historical raw checksum. File size, metadata and read stability checked.")
    valid_exposure = (all(not a["rate_unavailable_reason"] for a in acquisitions)
                      and any(a["selected_exposure_s"] for a in acquisitions))
    if not valid_exposure:
        warnings.append("Complete positive exposure unavailable. Pooled rates and Poisson comparison unavailable.")
    for a in acquisitions:
        warnings.extend(f"{a['filename']} · {msg}" for msg in a["timing_warnings"])
        if a.get("output_bins_warning"):
            warnings.append(f"{a['filename']} · {a['output_bins_warning']}")
        if a["rate_unavailable_reason"]:
            warnings.append(f"{a['filename']} · {a['rate_unavailable_reason']}")
    series = []
    for k, name in enumerate(names):
        reason = None if raw else unavailable.get(k)
        model = expected[k] if not raw and valid_exposure and not reason else None
        series.append(_series(name, hist[k], ties[k], edges, model, reason))
    pooled = sum(a["selected_exposure_s"] for a in acquisitions) if valid_exposure else None
    populations = []
    for region in regions:
        n = sum(a["regions"][region.name]["count"] for a in acquisitions)
        populations.append(dict(**asdict(region), count=n, rate_hz=n / pooled if pooled else None))
    report = dict(
        schema="ifm.raw_adjacent_pairs" if raw else "ifm.photon_pairs", schema_version=1,
        software_version=APP_VERSION, settings=asdict(cfg), population=POPULATIONS[cfg.population],
        input_files=[str(data.t3p_files[i]) for i in ids], timeline_mode=data.timeline_mode,
        reconstruction_files=[str(path) for path in data.t3p_files],
        acquisitions=acquisitions, selected_exposure_s=pooled, regions=populations,
        roi=rois.metadata() if rois else None, layout=SETS[cfg.layout] if rois else None,
        calibration_sha256=data.calibration_sha256, threshold_fallback=data.skirt_threshold_fallback_applied,
        charge_window_ns=data.charge_window_ns, maximum_span_ns=data.maximum_span_ns,
        recommended_charge_window_ns=data.recommended_charge_window_ns,
        recommendation_scope="Global original detector histogram, all processed files",
        tick_ns=TICK_NS, edges_ns=edges, series=series, warnings=warnings,
        classification="Distinct same-chip eight-neighbor raw pixels" if raw else CLASSIFICATION,
        boundary=("At least one" if cfg.boundary == "either" else "Both") +
                 " endpoints inside half-open rectangles (deduplicated union per region).",
        pairing="All i < j per acquisition, both times in inclusive preview interval. "
                "Differences rounded to nearest native tick. Left-closed, right-open bins."
                + (" Raw final edge included." if raw else "")
                + (" Original floating 500 ns cutoff before rounding."
                   if raw and cfg.maximum_ns == NEIGHBOR_DT_MAX_NS else ""),
        normalization="Each nonempty density = measured / total in calculated range / bin width (ns). "
                      "Reference overlay normalized independently. Undefined ratios are null.",
        poisson=None if raw else dict(available=bool(valid_exposure),
            model="Per-file observed ordered pixel-rate products × tick exposure, summed over files. "
                  "Slots from selected gate start, partial final slot, half weight for ties. "
                  "G_obs = measured / expected where expected > 0."))
    if cross:
        report["settings"]["cross"] = asdict(cross)
        describe_cross(report, cross, have_outputs)
    return report
