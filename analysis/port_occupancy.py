"""Phase 3: sparse alternative memberships and detector-local occupancy sensitivity.

Only captured export-selection clusters with a competing ROI category are
retained in memory. Each record is (acquisition-local photon ordinal, category,
minimum energy gap). Category 0 = outside all ports, 1..6 = port; second
layout adds 7. Repeated hits and multiple alternatives never duplicate events.
"""
from __future__ import annotations
import json
import numpy as np
from numba import njit, types
from numba.typed import List

SCENARIOS = ('strict', 'nominal', 'inclusive')
RECORD_DTYPE = np.dtype([('ordinal', '<i8'), ('category', 'u1'), ('gap_keV', '<f8')])
RECORD_TYPE = types.Tuple((types.int64, types.int64, types.float64))
MAX_RECORDS = 2_000_000  # explicit fail, never silently omit alternatives
DEFAULT_WINDOWS_NS = (10.4, 20., 30., 50., 100., 150., 200.)


def new_records():
    return List.empty_list(RECORD_TYPE)


@njit(cache=True, nogil=True)
def category(mask, layout):
    m = (int(mask) >> (layout*6)) & 63
    for p in range(6):
        if m & (1 << p):
            return p+1
    return 0


@njit(cache=True, nogil=True)
def capture_alternatives(records, limit, masks, max_gap, queue, size, x, y,
                         energy, max_energy, rep_x, rep_y, ordinal):
    if size < 2:
        return
    nominal = int(masks[int(rep_y), int(rep_x)])
    # Fast skip for clusters which never touch any ROI in either layout.
    touched = nominal
    for j in range(size):
        h = queue[j]
        touched |= int(masks[int(y[h]), int(x[h])])
    if touched == 0:
        return
    for s in range(2):
        n = category(nominal, s)
        gaps = np.full(7, np.inf)
        for j in range(size):
            h = queue[j]
            c = category(masks[int(y[h]), int(x[h])], s)
            if c != n:
                gaps[c] = min(gaps[c], max_energy-energy[h])
        for c in range(7):
            if gaps[c] <= max_gap:
                if len(records) >= limit:
                    raise ValueError('Port occupancy sparse-record limit exceeded; disable capture or narrow cuts/margins.')
                records.append((np.int64(ordinal), np.int64(s*7+c), gaps[c]))


class OccupancyCapture:
    def __init__(self):
        self.acquisitions = {}  # acquisition -> (nominal cluster count, sparse rows)
        self.record_count = 0

    def merge(self, acquisition, records, cluster_counts):
        if acquisition in self.acquisitions:
            raise ValueError('Duplicate occupancy acquisition index.')
        n = sum(map(len, records))
        if self.record_count+n > MAX_RECORDS:
            raise ValueError('Port occupancy sparse-record limit exceeded; disable capture or narrow cuts/margins.')
        rows = np.empty(n, dtype=RECORD_DTYPE)
        offset = pos = 0
        for rec, count in zip(records, cluster_counts):
            # Convert in compiled code rather than iterating a Numba list in Python.
            idx, cat, gap = _columns(rec)
            end = pos+len(idx)
            rows['ordinal'][pos:end] = idx+offset
            rows['category'][pos:end] = cat
            rows['gap_keV'][pos:end] = gap
            pos = end
            offset += count
        self.acquisitions[int(acquisition)] = (int(offset), rows)
        self.record_count += n


@njit(cache=True, nogil=True)
def _columns(records):
    idx = np.empty(len(records), np.int64)
    cat = np.empty(len(records), np.uint8)
    gap = np.empty(len(records), np.float64)
    for j in range(len(records)):
        idx[j], cat[j], gap[j] = records[j]
    return idx, cat, gap


def count_interval(row):
    """Hold unusable nominal assignments fixed; not bounds on physical truth."""
    n = row['nominal_inside']
    loss, gain = row['inside_to_outside'], row['outside_to_inside']
    return dict(min_count=n-loss, max_count=n+gain,
                decrease_percent=100*loss/n if n else None,
                increase_percent=100*gain/n if n else None)


def _selection(data, config, indices, masks, layout, ports, rows, eps):
    """Return local ordinal sets, without changing existing photon arrays."""
    t = data.toa_s[indices]
    e = data.energy_keV[indices]
    selected = ((t >= config.start_s) & (t <= config.end_s) & np.isfinite(e)
                & (e >= config.energy_min_keV) & (e <= config.energy_max_keV)
                & (data.bad_energy_pixels[indices] == 0))
    bitmask = sum(1 << (layout*6+p-1) for p in ports)
    nominal = selected & ((masks[data.y[indices].astype(np.int64),
                                 data.x[indices].astype(np.int64)] & bitmask) != 0)
    codes = rows['category']
    use = (codes//7 == layout) & (rows['gap_keV'] <= eps)
    ii = rows['ordinal'][use]
    if np.any(ii < 0) or np.any(ii >= len(indices)) or not np.all(selected[ii]):
        raise ValueError('Captured alternatives no longer align with reconstruction/cuts.')
    alternative_inside = np.isin(codes[use]%7, ports)
    loss = np.unique(ii[nominal[ii] & ~alternative_inside])
    gain = np.unique(ii[~nominal[ii] & alternative_inside])
    n = np.flatnonzero(nominal)
    strict = nominal.copy(); strict[loss] = False
    inclusive = nominal.copy(); inclusive[gain] = True
    return (np.flatnonzero(strict), n, np.flatnonzero(inclusive))


def occupancy_counts(times, start, end, width_ns, phase=0.):
    """Nonoverlapping full windows anchored at start + phase*width.

    Sparse run lengths of occupied bin indices; no dense exposure-sized array.
    The cut end is exclusive here. Partial windows excluded for all scenarios.
    Times must be sorted. Phase is in units of window widths.
    """
    width = width_ns*1e-9
    if not np.isfinite(width) or width <= 0 or width <= np.spacing(max(abs(start),abs(end))):
        raise ValueError('Integration window is too small or invalid for recorded timestamp precision.')
    origin = start + phase*width
    ratio = (end-origin)/width
    if not np.isfinite(ratio) or ratio >= 2**63:
        raise ValueError('Too many integration windows for int64 counts.')
    n = max(0, int(np.floor(ratio)))
    # Use the representable full-bin endpoint to avoid losing a complete bin
    # solely because the floating division rounded slightly below an integer.
    if origin+(n+1)*width <= end:
        n += 1
    elif n and origin+n*width > end:
        n -= 1
    if not n:
        return np.zeros(5, np.int64)
    return _sparse_runs(np.asarray(times,dtype=np.float64),origin,width,n)


@njit(cache=True, nogil=True)
def _sparse_runs(times, origin, width, n):
    """Count only occupied runs in a sorted stream, using O(1) extra memory."""
    lo = np.searchsorted(times, origin, side='left')
    hi = np.searchsorted(times, origin+n*width, side='left')
    occupied=single=double=photons=0
    previous=-1; run=0
    for j in range(lo,hi):
        t=times[j]
        b=int(np.floor((t-origin)/width))
        # Resolve rounding at exactly representable computed bin boundaries.
        if b>=0 and t<origin+b*width:
            b-=1
        elif b<n and t>=origin+(b+1)*width:
            b+=1
        if b<0 or b>=n:
            continue
        if b!=previous:
            if run:
                occupied+=1; single+=int(run==1); double+=int(run==2)
            previous=b; run=0
        run+=1; photons+=1
    if run:
        occupied+=1; single+=int(run==1); double+=int(run==2)
    return np.array((n-occupied,single,double,occupied-single-double,photons),np.int64)


def _occupancy_row(counts):
    zero, one, two, more, photons = map(int,counts)
    nonempty = one+two+more; total=zero+nonempty
    return dict(windows=total, empty=zero, single=one, double=two, three_or_more=more,
                nonempty=nonempty, photons=photons,
                p1_given_nonempty=one/nonempty if nonempty else None,
                p_ge2_given_nonempty=(two+more)/nonempty if nonempty else None,
                p1=one/total if total else None)


def sensitivity_report(data, layout, ports, eps, windows_ns, acquisitions=None, phase=0., progress=None):
    audit = data.localization; port = audit.ports
    if port is None or port.occupancy is None:
        raise ValueError('Reconstruct with port occupancy capture enabled.')
    cfg = audit.config
    ports = tuple(sorted(set(ports)))
    if layout not in (0,1) or not ports or any(p not in range(1,7) or port.rois.sets[layout][p-1] is None for p in ports):
        raise ValueError('Choose at least one defined port in one layout.')
    if not np.isfinite(eps) or eps < 0 or eps > port.thresholds[-1]:
        raise ValueError('Energy margin must be within the captured range.')
    windows = tuple(sorted(set(map(float,windows_ns))))
    if not windows or len(windows)>100 or any(not np.isfinite(w) or w<=0 for w in windows):
        raise ValueError('Supply 1–100 positive finite windows (ns).')
    if not np.isfinite(phase) or not 0<=phase<1:
        raise ValueError('Window phase must be in [0, 1).')
    ids = sorted(port.occupancy.acquisitions) if acquisitions is None else sorted(set(acquisitions))
    if not ids: raise ValueError('No acquisitions selected.')
    total_counts = np.zeros(3, np.int64)
    counts = np.zeros((len(windows),3,5),np.int64)
    per_acq=[]
    unknown_total=0
    occupancy_acquisitions=[]
    for i in ids:
        if progress: progress(f'Occupancy sensitivity: acquisition {i+1}…')
        n,rows=port.occupancy.acquisitions[i]
        indices=np.flatnonzero(data.acquisition_index==i)
        if len(indices)!=n: raise ValueError('Acquisition photon count differs from capture.')
        sel=_selection(data,cfg,indices,port.masks,layout,ports,rows,eps)
        ns=np.array([len(v) for v in sel],np.int64); total_counts+=ns
        if not ns[0]<=ns[1]<=ns[2]: raise ValueError('Invalid scenario count ordering.')
        # Defined ports within a layout are disjoint, so nominal counts can be summed.
        state=next(state for a,state in port.acquisitions if a==i)
        nominal_rows=port.rows(1,layout,0,state=state)
        expected=sum(nominal_rows[p-1]['nominal_inside'] for p in ports)
        if expected!=ns[1]: raise ValueError('Nominal occupancy selection differs from port diagnostics.')
        unknown=sum(nominal_rows[p-1]['unclassified_nominal_inside'] for p in ports)
        unknown_total+=unknown
        start=max(cfg.start_s,float(data.active_window_starts_s[i]))
        end=min(cfg.end_s,float(data.active_window_ends_s[i]))
        sub=np.zeros_like(counts)
        duration=data.acquisition_metadata[i].get("configured_duration_s")
        known=duration is not None and np.isfinite(duration) and duration>0
        eligible=known and end>start
        if eligible: occupancy_acquisitions.append(int(i))
        for s,ords in enumerate(sel):
            ts=data.toa_s[indices[ords]]
            if np.any(ts[1:]<ts[:-1]): raise ValueError('Acquisition timestamps are not sorted.')
            if eligible:
                for k,w in enumerate(windows): sub[k,s]=occupancy_counts(ts,start,end,w,phase)
        counts+=sub
        per_acq.append(dict(acquisition_index=i,filename=data.t3p_files[i],start_s=start,end_s=max(start,end),
            photon_counts=dict(zip(SCENARIOS,map(int,ns))),unclassified_nominal_inside=unknown,occupancy_exposure_eligible=bool(eligible),occupancy_omitted_reason=None if eligible else ("Unknown configured exposure" if not known else "No overlap with selected time interval"),windows=[dict(window_ns=w,**{s:_occupancy_row(sub[k,j]) for j,s in enumerate(SCENARIOS)}) for k,w in enumerate(windows)]))
    return dict(version=1,phase=3,roi=port.rois.metadata(),layout=('out','in')[layout],ports=list(ports),margin_keV=float(eps),
        window_phase_fraction=float(phase),capture_cuts=dict(start_s=cfg.start_s,end_s=cfg.end_s,energy_min_keV=cfg.energy_min_keV,energy_max_keV=cfg.energy_max_keV),
        photon_counts=dict(zip(SCENARIOS,map(int,total_counts))),unclassified_nominal_inside=unknown_total,
        count_sensitivity=dict(decrease=int(total_counts[1]-total_counts[0]),increase=int(total_counts[2]-total_counts[1]),
            decrease_percent=float(100*(total_counts[1]-total_counts[0])/total_counts[1]) if total_counts[1] else None,
            increase_percent=float(100*(total_counts[2]-total_counts[1])/total_counts[1]) if total_counts[1] else None),
        windows=[dict(window_ns=w,**{s:_occupancy_row(counts[k,j]) for j,s in enumerate(SCENARIOS)}) for k,w in enumerate(windows)],
        acquisitions=per_acq,occupancy_acquisitions=occupancy_acquisitions,calibration_sha256=data.calibration_sha256,charge_window_ns=data.charge_window_ns,maximum_span_ns=data.maximum_span_ns,
        timeline_mode=data.timeline_mode,threshold_fallback=data.skirt_threshold_fallback_applied,
        notes=['Only captured export-selection photons; unusable candidate energies retain their nominal membership in all scenarios.',
               'Strict/inclusive are scenario bounds on membership under the tested candidate rule, not confidence intervals or occupancy probability bounds.',
               'A union counts each photon once. ROI layouts are alternatives, not distinct acquisitions.',
               'Windows are nonoverlapping, half-open, anchored at the clipped start of each acquisition plus the selected fractional phase. Incomplete leading/trailing intervals are excluded. No cross-acquisition bins.',
               'Count intervals include all captured export-selected events; occupancy counts can be smaller because incomplete windows, events outside active exposure and acquisitions with unknown configured duration are omitted. Coverage is reported. Zero counted windows imply undefined probabilities, not zero probabilities.',
               'Occupancy is pooled by summing window counts, not averaging conditional probabilities. Floating-point timestamps are used without timing corrections.',
               'No nominal photon event or HDF5 data changed. A sensitivity test is not proof of photon-number resolution.'])


def save_report(path, report):
    with open(path,'w',encoding='utf-8') as f: json.dump(report,f,indent=2,allow_nan=False)
