"""Phase 2: optional read-only port-membership ambiguity observer.

All coordinates are the *assembled detector* coordinates used by the nominal
reconstruction. ROI bounds are half-open. Independent object-out/in layouts
are evaluated on the same acquisition, never summed or inferred from filenames.
No per-photon diagnostic information is retained or exported.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import hashlib
import json
from pathlib import Path

import numpy as np
from numba import njit

WIDTH, HEIGHT = 512, 256
SETS = ('out', 'in')
PORTS = 6
BITS = 12
FIELDS = ('touching', 'nominal_inside', 'usable_nominal_inside', 'unusable_touching')
TOUCH, NOMINAL, USABLE_NOMINAL, UNKNOWN_TOUCH = range(len(FIELDS))
# Which direction could membership change from the nominal assignment?
INSIDE_TO_OUTSIDE, OUTSIDE_TO_INSIDE = range(2)

@dataclass(frozen=True)
class PortROIs:
    path: str
    sha256: str
    shared: bool
    out: tuple
    inside: tuple

    @property
    def sets(self):
        return (self.out, self.inside)

    def metadata(self):
        return dict(format='IFM port ROIs', version=1, geometry=[WIDTH, HEIGHT],
                    path=self.path, sha256=self.sha256, shared=self.shared,
                    rois={'out': self.out, 'in': self.inside},
                    bounds_convention='Zero-based detector x0 <= x < x1, y0 <= y < y1.')


def load_port_rois(path):
    path = Path(path).resolve()
    raw = path.read_bytes()
    payload = json.loads(raw)
    if (not isinstance(payload, dict) or payload.get('format') != 'IFM port ROIs'
            or type(payload.get('version')) is not int or payload['version'] != 1
            or payload.get('geometry') != [WIDTH, HEIGHT]):
        raise ValueError('Expected IFM port ROIs version 1 with geometry [512, 256].')
    if type(payload.get('shared')) is not bool or not isinstance(payload.get('rois'), dict):
        raise ValueError('ROI file requires shared (boolean) and rois (object).')
    sets = []
    for key in SETS:
        entries = payload['rois'].get(key)
        if not isinstance(entries, list) or len(entries) != PORTS:
            raise ValueError(f'{key}: expected six port entries.')
        occupied = np.zeros((HEIGHT, WIDTH), dtype=bool)
        parsed = []
        for port, bounds in enumerate(entries, 1):
            if bounds is None:
                parsed.append(None)
                continue
            if not isinstance(bounds, list) or len(bounds) != 4 or any(type(v) is not int for v in bounds):
                raise ValueError(f'{key} Port {port}: four integer bounds or null required.')
            x0, x1, y0, y1 = bounds
            if not (0 <= x0 < x1 <= WIDTH and 0 <= y0 < y1 <= HEIGHT):
                raise ValueError(f'{key} Port {port}: empty region or bounds outside detector.')
            region = occupied[y0:y1, x0:x1]
            if np.any(region):
                raise ValueError(f'{key} Port {port}: overlaps another port in the same layout.')
            region[:] = True
            parsed.append(tuple(bounds))
        sets.append(tuple(parsed))
    if payload['shared'] and sets[0] != sets[1]:
        raise ValueError('Shared ROI sets must match exactly.')
    if not any(b is not None for row in sets for b in row):
        raise ValueError('At least one port ROI must be defined.')
    return PortROIs(str(path), hashlib.sha256(raw).hexdigest(), payload['shared'], *sets)


def membership_map(rois):
    """Bit k=0..5 for out ports, 6..11 for in ports; no overlap within a layout."""
    masks = np.zeros((HEIGHT, WIDTH), dtype=np.uint16)
    for s, regions in enumerate(rois.sets):
        for p, bounds in enumerate(regions):
            if bounds is not None:
                x0, x1, y0, y1 = bounds
                masks[y0:y1, x0:x1] |= np.uint16(1 << (s*PORTS+p))
    return masks


def new_port_state(thresholds):
    return (np.zeros((2, 5, BITS, len(FIELDS)), dtype=np.int64),
            np.zeros((2, 5, BITS, len(thresholds), 2), dtype=np.int64))


@njit(cache=True, nogil=True)
def observe_ports(state, masks, thresholds, queue, size, x, y, energy, usable,
                  selected, max_energy, rep_x, rep_y, group):
    """Count ambiguity iff a candidate lies on the opposite side of a boundary.

    For any port, the minimum energy gap to an opposite-membership hit is
    equivalent to testing ALL distinct candidate pixels; repeated hits cannot
    inflate counts because the minimum gap is taken once per cluster/port.
    Fully unusable clusters are flagged separately, never called certain.
    """
    totals, ambiguous = state
    nominal = int(masks[int(rep_y), int(rep_x)])
    touched = nominal
    # Most clusters never touch any port. No per-port work for those clusters.
    for j in range(size):
        h = queue[j]
        touched |= int(masks[int(y[h]), int(x[h])])
    if touched == 0:
        return
    for bit in range(BITS):
        flag = 1 << bit
        if not (touched & flag):
            continue
        is_inside = (nominal & flag) != 0
        # A singlet (or only same-position repeats) has no opposite membership.
        gap = np.inf
        if usable and size > 1:
            for j in range(size):
                h = queue[j]
                inside = (int(masks[int(y[h]), int(x[h])]) & flag) != 0
                if inside != is_inside:
                    gap = min(gap, max_energy - energy[h])
        start = np.searchsorted(thresholds, gap, side='left') if np.isfinite(gap) else len(thresholds)
        direction = INSIDE_TO_OUTSIDE if is_inside else OUTSIDE_TO_INSIDE
        for pop in range(2):
            if pop == 1 and not selected:
                continue
            totals[pop,group,bit,TOUCH] += 1
            if is_inside:
                totals[pop,group,bit,NOMINAL] += 1
                if usable:
                    totals[pop,group,bit,USABLE_NOMINAL] += 1
            if not usable:
                totals[pop,group,bit,UNKNOWN_TOUCH] += 1
            else:
                for k in range(start, len(thresholds)):
                    ambiguous[pop,group,bit,k,direction] += 1


class PortAccumulator:
    def __init__(self, rois, thresholds, capture_occupancy=False):
        from analysis.port_occupancy import OccupancyCapture
        self.occupancy = OccupancyCapture() if capture_occupancy else None
        self.rois = rois
        self.thresholds = np.asarray(thresholds, dtype=np.float64)
        self.masks = membership_map(rois)
        self.state = new_port_state(self.thresholds)
        self.acquisitions = []

    def merge_acquisition(self, states, acquisition_index):
        subtotal = new_port_state(self.thresholds)
        for state in states:
            for target, sub, source in zip(self.state, subtotal, state):
                target += source
                sub += source
        self.acquisitions.append((int(acquisition_index), subtotal))

    def rows(self, population, layout, threshold_index, group=None, state=None):
        """Numbers for one ROI layout, one threshold and optional hit-count group."""
        totals, amb = self.state if state is None else state
        sl = slice(layout*PORTS, (layout+1)*PORTS)
        a = totals[population,:,sl,:]
        b = amb[population,:,sl,threshold_index,:]
        exact = amb[population,:,sl,0,:]
        if group is None:
            a,b,exact = a.sum(axis=0),b.sum(axis=0),exact.sum(axis=0)
        else:
            a,b,exact = a[group],b[group],exact[group]
        result = []
        for i, bounds in enumerate(self.rois.sets[layout]):
            if bounds is None:
                result.append(dict(port=i+1, bounds=None, defined=False))
                continue
            row = {name: int(a[i,k]) for k,name in enumerate(FIELDS)}
            n = row['nominal_inside']
            usable_touch = row['touching']-row['unusable_touching']
            a_in, a_out = map(int,b[i]); ex_in, ex_out = map(int,exact[i])
            row.update(port=i+1,bounds=bounds,defined=True,
                       pixel_count=(bounds[1]-bounds[0])*(bounds[3]-bounds[2]),
                       exact_inside_to_outside=ex_in,exact_outside_to_inside=ex_out,
                       exact_boundary_ties=ex_in+ex_out,
                       inside_to_outside=a_in,outside_to_inside=a_out,
                       boundary_ambiguities=a_in+a_out,
                       usable_touching=usable_touch,
                       unclassified_nominal_inside=n-row['usable_nominal_inside'],
                       ambiguity_percent_of_usable_touching=100*(a_in+a_out)/usable_touch if usable_touch else None,
                       ambiguous_inside_percent_of_nominal=100*a_in/n if n else None)
            from analysis.port_occupancy import count_interval
            row.update(count_interval(row))
            result.append(row)
        return result

    def report(self, config, localization_totals, provenance=None):
        from analysis.localization_diagnostics import GROUPS, POPULATIONS, ALL, USABLE
        def summarize(state, totals):
            populations = []
            for p,name in enumerate(POPULATIONS):
                layouts = {}
                for s,key in enumerate(SETS):
                    layouts[key] = [dict(threshold_keV=float(t),
                        ports=self.rows(p,s,k,state=state),
                        by_hit_count={label:self.rows(p,s,k,g,state) for g,label in enumerate(GROUPS)})
                        for k,t in enumerate(self.thresholds)]
                populations.append(dict(population=name, total_clusters=int(totals[p,:,ALL].sum()),
                    fully_usable_clusters=int(totals[p,:,USABLE].sum()), layouts=layouts))
            return populations
        result = dict(version=1, phase=2, source=self.rois.metadata(),
            capture_config=asdict(config), thresholds_keV=self.thresholds.tolist(),
            populations=summarize(self.state, localization_totals),
            acquisitions=[dict(acquisition_index=i, totals=state[0].tolist(), ambiguity_counts=state[1].tolist())
                          for i,state in self.acquisitions],
            acquisition_array_axes=dict(totals=['population','hit_count_group','out_ports_1_to_6_then_in_ports_1_to_6','field'],
                ambiguity_counts=['population','hit_count_group','out_ports_1_to_6_then_in_ports_1_to_6','threshold','direction'],
                fields=list(FIELDS), directions=['inside_to_outside','outside_to_inside'], groups=list(GROUPS),populations=list(POPULATIONS)),
            notes=['Each ROI layout is evaluated independently on the same acquired data. Never sum out/in layouts or infer acquisition state from a filename.',
                'The first threshold is exactly zero. A competing hit must be within the inclusive energy margin of the nominal maximum and on the opposite side of the ROI boundary.',
                'Repeated hits cannot multiply the ambiguity count; all candidate hits are examined and each cluster counted once per port.',
                'Unusable touching clusters are reported separately; no physical confidence is implied by a unique numerical maximum.',
                'All and captured export selection use the same rules as phase 1. Counts are not corrected or used to reposition or reject photons.',
                'Ambiguity percentages use fully usable clusters touching the port (at least one constituent hit in the ROI). Opposite-direction counts are disjoint for a given port; a cluster may affect multiple ports.'])
        if provenance is not None:
            result['provenance'] = provenance
        return result

    def save_report(self, path, localization, data=None):
        provenance = None if data is None else dict(calibration_file=data.calibration_file,
            calibration_sha256=data.calibration_sha256, t3p_files=data.t3p_files,
            charge_window_ns=data.charge_window_ns, maximum_span_ns=data.maximum_span_ns,
            timeline_mode=data.timeline_mode, threshold_fallback=data.skirt_threshold_fallback_applied)
        report = self.report(localization.config, localization.state[0], provenance)
        with open(path,'w',encoding='utf-8') as handle:
            json.dump(report,handle,indent=2,allow_nan=False)
