"""Phase 8: consolidated QA snapshot; independent of photon-event HDF5.

Only completed diagnostics are included. Captured cuts/ROIs are distinguished
from current selections; this is not a pass/fail certificate of PNR.
"""
from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from analysis.timing_diagnostics import photon_timing_report
from analysis.localization_diagnostics import POPULATIONS
from core.calibration import summarize_calibration_audits
from analysis.histograms import photon_energy_mask

KEYS = ('start_s', 'end_s', 'energy_min_keV', 'energy_max_keV')
PHASES = {3:'port_occupancy', 4:'merging', 5:'charge_window', 6:'dead_time', 7:'roi_size'}


def json_value(value):
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, Path): return str(value)
    raise TypeError(f'Unsupported diagnostic JSON value: {type(value).__name__}')


def same_cuts(settings, cuts, time_only=False):
    return isinstance(settings, dict) and all(settings.get(k)==cuts[k] for k in KEYS[:2 if time_only else 4])


def same_roi(metadata, rois):
    if metadata is None: return rois is None
    if rois is None: return False
    return metadata.get('sha256') == rois.metadata().get('sha256') and metadata.get('rois') == rois.metadata().get('rois')


def build_report(data, context, *, dataset_label='', rois=None, completed=None, progress=None):
    """Snapshot reports from the same in-memory reconstruction, including stale flags.

    UI invalidates computed reports when their parameters change. Captured
    diagnostics can intentionally remain available after cut/ROI changes.
    Do not rerun expensive diagnostics or silently fill missing results.
    """
    if data is None: raise ValueError('Reconstruct photons first.')
    cuts={k:float(context[k]) for k in KEYS}
    if not all(np.isfinite(v) for v in cuts.values()) or cuts['start_s']>=cuts['end_s'] or cuts['energy_min_keV']>=cuts['energy_max_keV']:
        raise ValueError('Invalid QA time or energy bounds.')
    progress=progress or (lambda _: None)
    progress('Collecting reconstruction provenance and selected counts…')
    # Same inclusive selection as HDF5 exporter, in bounded chunks.
    first=int(np.searchsorted(data.toa_s,cuts['start_s'],side='left'))
    last=int(np.searchsorted(data.toa_s,cuts['end_s'],side='right'))
    nvalid=nselected=0
    for lo in range(first,last,1_000_000):
        hi=min(lo+1_000_000,last); e=data.energy_keV[lo:hi]; bad=data.bad_energy_pixels[lo:hi]
        nvalid+=int(np.count_nonzero(np.isfinite(e)&(bad==0)))
        nselected+=int(np.count_nonzero(photon_energy_mask(e,bad,cuts['energy_min_keV'],cuts['energy_max_keV'])))
    report=dict(schema='ifm.photon_reconstruction_diagnostics',schema_version=1,
        created_utc=datetime.now(timezone.utc).isoformat(),dataset_label=dataset_label,
        current_selection=cuts,selection_counts=dict(all_reconstructed=len(data.toa_s),in_time_cut=last-first,
            invalid_energy=last-first-nvalid,valid_outside_energy=nvalid-nselected,selected_for_export=nselected),
        provenance=dict(calibration_file=data.calibration_file,calibration_sha256=data.calibration_sha256,
            t3p_files=list(data.t3p_files),raw_file_sizes_bytes=data.file_sizes_bytes,
            acquisition_metadata=data.acquisition_metadata,active_window_starts_s=data.active_window_starts_s,
            active_window_ends_s=data.active_window_ends_s,timeline_mode=data.timeline_mode,
            charge_window_ns=data.charge_window_ns,maximum_span_ns=data.maximum_span_ns,
            recommended_charge_window_ns=data.recommended_charge_window_ns,
            threshold_fallback=data.skirt_threshold_fallback_applied,cpu_workers=data.cpu_workers,
            raw_pixel_events=data.raw_pixel_events,rejected_geometry_records=data.rejected_geometry_records,
            span_rejected_links=data.span_rejected_links,current_roi=rois.metadata() if rois else None),
        calibration_audit=summarize_calibration_audits(data.acquisition_metadata),diagnostics={},
        warnings=['This report is a QA snapshot, not a PNR certification or physical loss correction.',
            'Missing diagnostics have not been computed; no assumed zero is substituted.',
            'Current-selection counts are export-eligible counts, not proof that an HDF5 file has been written.',
            'Unknown exposure, unusable energies and omitted model populations must be interpreted using each subreport.',
            'Preprocessor occupancy pools complete per-acquisition windows; downstream analysis may use a continuous selected interval and incident-photon efficiency correction. Do not equate the two probabilities.',
            'Historical raw-file hashes are unavailable; calibration XML hash is recorded. No new per-event fields or alternative HDF5 datasets.'])
    entries=report['diagnostics']
    def add(name, payload, matches_cuts=None, matches_roi=None, scope=''):
        entries[name]=dict(status='not_computed' if payload is None else ('different_selection' if matches_cuts is False or matches_roi is False else 'available'),
                           matches_current_cuts=matches_cuts,matches_current_roi=matches_roi,scope=scope,report=payload)
    timing=photon_timing_report(data) if data.photon_timing is not None else None
    add('timing',timing,same_cuts(timing['selection'],cuts) if timing else None,scope='Captured timing selection')
    loc=data.localization
    if loc is None:
        add('localization',None); add('port_boundary',None)
    else:
        progress('Collecting captured localization and port diagnostics…')
        r=loc.report(); r['ambiguity_maps']=[]
        for name,image in zip(POPULATIONS,loc.state[4]):
            yy,xx=np.nonzero(image); r['ambiguity_maps'].append(dict(population=name,x=xx,y=yy,counts=image[yy,xx]))
        cm=loc.config.matches_selection(*(cuts[k] for k in KEYS))
        add('localization',r,cm,scope='All clusters and captured export selection')
        p=loc.ports
        add('port_boundary',p.report(loc.config,loc.state[0]) if p else None,cm if p else None,
            same_roi(p.rois.metadata(),rois) if p else None,scope='Both captured ROI layouts; per-port counts')
    completed=completed or {}
    for phase,name in PHASES.items():
        r=completed.get(name)
        if r is None: add(name,None); continue
        if r.get('phase')!=phase: raise ValueError(f'Unexpected phase for {name}.')
        if r.get('calibration_sha256',data.calibration_sha256)!=data.calibration_sha256:
            raise ValueError(f'{name} calibration does not match this reconstruction.')
        settings=r.get('capture_cuts' if phase==3 else 'settings',{})
        roi=r.get({3:'roi',4:'roi_definitions',5:'roi',6:'roi',7:'source_roi'}[phase])
        if phase==6 and r.get("spots"):
            s=r["spots"]["settings"]
            match=same_cuts({**settings, **s},cuts,time_only=s["population"]!="selected")
            add(name,r,match,same_roi(roi,rois),scope="Raw hit maps plus preview spot and photon statistics")
            continue
        add(name,r,same_cuts(settings,cuts,time_only=phase==6),same_roi(roi,rois),
            scope='Raw time interval only; no energy cut' if phase==6 else 'See subreport acquisition, layout, port and population settings')
    pixel = completed.get("pixel_recovery")
    if pixel is not None:
        if pixel["schema"]!="ifm.pixel_recovery" or pixel["calibration_sha256"]!=data.calibration_sha256:
            raise ValueError("Unexpected pixel report.")
        add("pixel_recovery", pixel, same_cuts(pixel["settings"],cuts,time_only=True),
            same_roi(pixel["roi"],rois), scope="Raw physical pixel, preview time only")
    # Preserve the original snapshot when neither optional scan was run.
    for name in ("raw_adjacent_pairs", "photon_pairs"):
        r = completed.get(name)
        if r is not None:
            if r["schema"] != f"ifm.{name}" or r["calibration_sha256"] != data.calibration_sha256:
                raise ValueError(f"Unexpected pair report for {name}.")
            add(name, r, same_cuts(r["settings"], cuts, time_only=r["settings"]["population"] != "selected"),
                same_roi(r["roi"], rois), scope=r["population"])
    return report


def save_report(path, report):
    """Atomic strict JSON write; never replace an existing report on failure."""
    path=Path(path); tmp=None
    try:
        with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=path.parent,prefix=path.name+'.',suffix='.partial',delete=False) as f:
            tmp=f.name
            json.dump(report,f,ensure_ascii=False,indent=2,allow_nan=False,default=json_value)
        os.replace(tmp,path)
    finally:
        if tmp is not None and os.path.exists(tmp): os.unlink(tmp)
    return str(path)
