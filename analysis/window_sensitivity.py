"""Phase 5: repeat the unchanged reconstruction at alternative link windows.

Only one acquisition and one alternative reconstruction are retained at a time.
The production dataset is read-only; the nominal rerun must reproduce it.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path
import json
import numpy as np
from core.reconstruction import sha256_file
from core.calibration import load_calibration_matrices
from core.t3p_reader import load_advacam_t3p, selected_acquisitions
from core.charge_sharing import cluster_charge_sharing
from analysis.port_diagnostics import membership_map
from analysis.port_occupancy import occupancy_counts, _occupancy_row

COLUMNS = ('x','y','toa_s','energy_keV','tot_sum','cluster_size','bad_energy_pixels','cluster_span_ns','chip_id')
POPULATIONS = ('all','export')
GROUPS = ('1','2','3','4','5+')

@dataclass(frozen=True)
class SweepConfig:
    start_s: float
    end_s: float
    energy_min_keV: float
    energy_max_keV: float
    link_windows_ns: tuple = (100.,150.,170.,190.,210.,230.)
    integration_windows_ns: tuple = (10.4,20.,50.,100.,200.)
    phase: float = 0.
    high_energy_keV: float = 39.75
    energy_bin_keV: float = 1.
    energy_plot_max_keV: float = 80.
    layout: int = 0
    ports: tuple = (1,2,3,4,5,6)

    def validate(self, nominal, span, rois):
        values = (self.start_s,self.end_s,self.energy_min_keV,self.energy_max_keV,self.phase,
                  self.high_energy_keV,self.energy_bin_keV,self.energy_plot_max_keV,nominal,span)
        if not all(np.isfinite(v) for v in values): raise ValueError('All settings must be finite.')
        if not (self.start_s<self.end_s and self.energy_min_keV<self.energy_max_keV and 0<=self.phase<1):
            raise ValueError('Use increasing time/energy cuts and a phase in [0,1).')
        if min(self.high_energy_keV,self.energy_bin_keV,self.energy_plot_max_keV)<=0: raise ValueError('Positive energy threshold, bin and range required.')
        bins=self.energy_plot_max_keV/self.energy_bin_keV
        if not np.isfinite(bins) or not 1<=bins<=2000 or abs(bins-round(bins))>1e-8: raise ValueError('Energy range must contain 1–2000 complete bins.')
        links=tuple(sorted(set(map(float,self.link_windows_ns))|{float(nominal)}))
        widths=tuple(sorted(set(map(float,self.integration_windows_ns))))
        if not self.link_windows_ns or len(links)>20 or any(not np.isfinite(w) or not 0<w<=span for w in links): raise ValueError('Supply 1–20 link windows including nominal; each must be positive and ≤ fixed maximum span.')
        if not widths or len(widths)>30 or any(not np.isfinite(w) or w<=0 for w in widths): raise ValueError('Supply 1–30 positive integration windows.')
        if self.layout not in (0,1): raise ValueError('Invalid ROI layout.')
        if rois is not None and (not self.ports or any(p not in range(1,7) or rois.sets[self.layout][p-1] is None for p in self.ports)):
            raise ValueError('Select at least one defined port for the occupancy union.')
        return links,widths,np.linspace(0,self.energy_plot_max_keV,round(bins)+1)


def _empty(ne,nw,scopes):
    return dict(clusters=np.zeros((2,5),np.int64),valid=np.zeros((2,5),np.int64),high=np.zeros((2,5),np.int64),
        under=np.zeros((2,5),np.int64),over=np.zeros((2,5),np.int64),spectrum=np.zeros((2,5,ne),np.int64),
        ports=np.zeros((2,12),np.int64),union=np.zeros(2,np.int64),occupancy=np.zeros((2,scopes,nw,5),np.int64),
        occupancy_acquisitions=0,span_rejected_links=0)


def summarize(result, offset, start, end, known_exposure, cfg, widths, edges, masks=None):
    """One reconstruction; cuts exactly match exporter. Counts include end; occupancy uses full half-open bins."""
    x,y,t,e,_,size,bad,_,_=result[:9]
    t=t+offset
    if len(t)>1 and np.any(t[1:]<t[:-1]):
        order=np.argsort(t,kind='mergesort'); x,y,t,e,size,bad=(v[order] for v in (x,y,t,e,size,bad))
    scopes=2 if masks is not None else 1
    out=_empty(len(edges)-1,len(widths),scopes)
    out['span_rejected_links']=int(result[9])
    # Chunk aggregate histograms to bound temporary arrays.
    union_bits=sum(1<<(6*cfg.layout+p-1) for p in set(cfg.ports)) if masks is not None else 0
    for lo in range(0,len(t),1_000_000):
        sl=slice(lo,lo+1_000_000); E=e[sl]; T=t[sl]; g=np.minimum(size[sl],5)-1
        if np.any(g<0): raise ValueError('Invalid cluster size.')
        valid=(bad[sl]==0)&np.isfinite(E)
        selected=valid&(T>=cfg.start_s)&(T<=cfg.end_s)&(E>=cfg.energy_min_keV)&(E<=cfg.energy_max_keV)
        bits=masks[y[sl].astype(np.int64),x[sl].astype(np.int64)] if masks is not None else None
        for p,m in enumerate((np.ones(len(T),bool),selected)):
            out['clusters'][p]+=np.bincount(g[m],minlength=5)
            for key,condition in (('valid',valid),('high',valid&(E>=cfg.high_energy_keV)),('under',valid&(E<edges[0])),('over',valid&(E>edges[-1]))):
                out[key][p]+=np.bincount(g[m&condition],minlength=5)
            for j in range(5): out['spectrum'][p,j]+=np.histogram(E[m&valid&(g==j)],edges)[0]
            if bits is not None:
                b=bits[m]
                for j in range(12): out['ports'][p,j]+=np.count_nonzero(b&(1<<j))
                out['union'][p]+=np.count_nonzero(b&union_bits)
    if known_exposure:
        out['occupancy_acquisitions']=1
        # Only timestamp arrays of the current selected population/union are temporary.
        for p in range(2):
            a,b=(start,end) if p==0 else (max(start,cfg.start_s),min(end,cfg.end_s))
            if b<=a: continue
            sel=np.ones(len(t),bool) if p==0 else ((bad==0)&np.isfinite(e)&(t>=cfg.start_s)&(t<=cfg.end_s)&(e>=cfg.energy_min_keV)&(e<=cfg.energy_max_keV))
            for s in range(scopes):
                if s==1:
                    # Build a boolean mask in chunks rather than an acquisition-sized
                    # integer index array and full coordinate conversions.
                    union=sel.copy()
                    for lo in range(0,len(t),1_000_000):
                        sl=slice(lo,lo+1_000_000)
                        union[sl]&=(masks[y[sl].astype(np.int64),x[sl].astype(np.int64)]&union_bits)!=0
                    tt=t[union]
                    del union
                else: tt=t if p==0 else t[sel]
                for k,w in enumerate(widths): out['occupancy'][p,s,k]=occupancy_counts(tt,a,b,w,cfg.phase)
                del tt
    return out


def _merge(dst,src):
    for k in dst: dst[k]+=src[k]


def _pack(state,widths,rois,cfg):
    pops={}
    for p,name in enumerate(POPULATIONS):
        n=int(state['clusters'][p].sum()); valid=int(state['valid'][p].sum()); high=int(state['high'][p].sum())
        pop=dict(clusters=n,valid_energy=valid,high_energy=high,high_fraction=high/valid if valid else None,
                 sizes=state['clusters'][p].tolist(),valid_sizes=state['valid'][p].tolist(),high_sizes=state['high'][p].tolist(),
                 spectrum_by_size=state['spectrum'][p].tolist(),energy_underflow=state['under'][p].tolist(),energy_overflow=state['over'][p].tolist(),
                 ports=None,union_count=None,occupancy={})
        if rois is not None:
            pop['ports']={name:[int(state['ports'][p,6*s+j]) if bounds is not None else None for j,bounds in enumerate(rois.sets[s])] for s,name in enumerate(('out','in'))}
            pop['union_count']=int(state['union'][p])
        for s,name2 in enumerate(('detector','port_union')[:state['occupancy'].shape[1]]):
            pop['occupancy'][name2]=[dict(window_ns=w,**_occupancy_row(state['occupancy'][p,s,k])) for k,w in enumerate(widths)] if state['occupancy_acquisitions'] else None
        pops[name]=pop
    return dict(populations=pops,occupancy_acquisitions=int(state['occupancy_acquisitions']),span_rejected_links=int(state['span_rejected_links']))


def _verify_nominal(data,result,i,offset):
    indices=np.flatnonzero(data.acquisition_index==i)
    if len(indices)!=len(result[2]): raise ValueError(f'Nominal rerun count mismatch in acquisition {i+1}. Reconstruct again before sweeping.')
    times=result[2]+offset
    order=np.argsort(times,kind='mergesort') if np.any(times[1:]<times[:-1]) else None
    for k,name in enumerate(COLUMNS):
        arr=times if k==2 else result[k]
        for lo in range(0,len(indices),1_000_000):
            sl=slice(lo,lo+1_000_000)
            actual=arr[sl] if order is None else arr[order[sl]]
            if not np.array_equal(actual,getattr(data,name)[indices[sl]],equal_nan=True):
                raise ValueError(f'Nominal rerun mismatch ({name}, acquisition {i+1}); no sensitivity report produced.')


def _signature(path):
    s=Path(path).stat(); return (s.st_size,s.st_mtime_ns)


def sweep_report(data,cfg,rois=None,acquisitions=None,progress=None):
    """Re-read raw files and call the existing public reconstruction wrapper.

    Nominal rerun compared against all nine production arrays. Raw data identity
    is checked by metadata/size and stability during sweep, not a historical hash.
    """
    links,widths,edges=cfg.validate(data.charge_window_ns,data.maximum_span_ns,rois)
    ids=tuple(range(len(data.t3p_files))) if acquisitions is None else tuple(sorted(set(acquisitions)))
    if not ids or any(i not in range(len(data.t3p_files)) for i in ids): raise ValueError('Invalid acquisition selection.')
    if data.acquisition_index is None: raise ValueError('Missing production acquisition indices.')
    if sha256_file(data.calibration_file)!=data.calibration_sha256: raise ValueError('Calibration XML changed since nominal reconstruction.')
    calibration=load_calibration_matrices(data.calibration_file)
    rows=selected_acquisitions(data.source_folder,data.t3p_files,timeline_mode=data.timeline_mode)
    if [str(Path(r['path']).resolve()) for r in rows]!=[str(Path(p).resolve()) for p in data.t3p_files]: raise ValueError('Acquisition order changed.')
    masks=membership_map(rois) if rois is not None else None
    totals={w:_empty(len(edges)-1,len(widths),2 if masks is not None else 1) for w in links}
    audit=[]; signatures={}
    # Baseline first, then alternatives, so changed inputs fail early per acquisition.
    run_order=(float(data.charge_window_ns),)+tuple(w for w in links if w!=data.charge_window_ns)
    for i in ids:
        row=rows[i]; meta=data.acquisition_metadata[i]; path=row['path']; sig=_signature(path); signatures[path]=sig
        duration=float(row['duration']) if row['duration'] is not None else None
        if (row['offset_s']!=meta['offset_s'] or duration!=meta['configured_duration_s'] or row['threshold_keV']!=meta['threshold_keV'] or row['fields']!=meta['metadata'] or sig[0]!=meta['diagnostics']['file_size_bytes']):
            raise ValueError(f'Acquisition metadata or file size changed: {Path(path).name}.')
        if progress: progress(f'Window sweep: reading {Path(path).name} ({i+1})…')
        t,tot,idx,diagnostics=load_advacam_t3p(path,duration,clip_to_duration=data.timeline_mode=='contiguous')
        if diagnostics['valid_pixel_records']!=meta['diagnostics']['valid_pixel_records']: raise ValueError('Raw record count changed.')
        start=float(data.active_window_starts_s[i]); end=float(data.active_window_ends_s[i]); offset=row['offset_s']
        if duration is not None and (start!=offset or end!=offset+duration): raise ValueError('Active exposure differs from production.')
        acq=dict(acquisition_index=i,filename=Path(path).name,offset_s=offset,configured_duration_s=duration,raw_hits=len(t),source_size_bytes=sig[0],source_mtime_ns=sig[1],nominal_verified=False,windows=[])
        for w in run_order:
            if progress: progress(f'{Path(path).name}: reconstructing {w:g} ns (fixed span {data.maximum_span_ns:g} ns)…')
            result=cluster_charge_sharing(t,tot,idx,*calibration,w*1e-9,data.maximum_span_ns*1e-9,cpu_workers=data.cpu_workers,
                    fallback_threshold_keV=row['threshold_keV'] if data.skirt_threshold_fallback_applied else 0.,nominal_threshold_keV=row['threshold_keV'])
            if w==data.charge_window_ns:
                _verify_nominal(data,result,i,offset); acq['nominal_verified']=True
            state=summarize(result,offset,start,end,duration is not None,cfg,widths,edges,masks)
            _merge(totals[w],state); acq['windows'].append(dict(link_window_ns=w,**_pack(state,widths,rois,cfg)))
            del result,state
        del t,tot,idx
        acq['windows'].sort(key=lambda r:r['link_window_ns']); audit.append(acq)
    if (any(_signature(p)!=s for p,s in signatures.items()) or sha256_file(data.calibration_file)!=data.calibration_sha256
            or selected_acquisitions(data.source_folder,data.t3p_files,timeline_mode=data.timeline_mode)!=rows):
        raise ValueError('Input changed during sweep; report discarded.')
    results=[dict(link_window_ns=w,is_nominal=w==data.charge_window_ns,**_pack(totals[w],widths,rois,cfg)) for w in links]
    baseline=next(r for r in results if r['is_nominal'])
    for r in results:
        for name,p in r['populations'].items():
            n=baseline['populations'][name]['clusters']; p['relative_count_percent']=100*p['clusters']/n if n else None
    return dict(version=1,phase=5,settings=asdict(cfg),energy_edges_keV=edges.tolist(),nominal_window_ns=data.charge_window_ns,
        maximum_span_ns=data.maximum_span_ns,calibration_sha256=data.calibration_sha256,calibration_file=data.calibration_file,
        timeline_mode=data.timeline_mode,threshold_fallback=data.skirt_threshold_fallback_applied,cpu_workers=data.cpu_workers,
        roi=rois.metadata() if rois is not None else None,results=results,acquisitions=audit,
        notes=['Nominal rerun verified against all nine event arrays for each selected acquisition; no nominal data modified.',
               'All includes unresolved calibration failures in counts; spectra/high energy require valid energy. Export matches inclusive time and energy cuts, finite energy, zero unresolved calibration failures.',
               'Occupancy uses full half-open nonoverlapping windows with phase anchored to each clipped acquisition start, pooled by adding window counts. All population uses configured full exposure. Unknown exposure omitted from occupancy only.',
               'ROI layouts are alternatives; union uses selected layout and ports without duplicate events. Maximum span, clock, calibration, localization and fallback fixed.',
               'Raw identity checked by size/metadata and stability during sweep, not historical raw-file hash. Nominal verification is not independent physical validation.',
               'Sensitivity to clustering window is not a direct measurement of true merging/splitting; fixed maximum span can constrain results.'] )


def save_report(path,report):
    with open(path,'w',encoding='utf-8') as f: json.dump(report,f,indent=2,allow_nan=False)
