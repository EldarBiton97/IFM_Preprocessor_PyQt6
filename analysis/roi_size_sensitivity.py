"""Phase 7: centered aperture sweep, using the original localization observer.

Alternative ROIs are diagnostic only. Reconstruct once per size/acquisition
with the production settings, verify all event arrays, then discard that rerun.
No additional HDF5 photon fields or changes to the production dataset.
"""
from dataclasses import dataclass, asdict
from pathlib import Path
import json
import numpy as np
from core.reconstruction import sha256_file
from core.calibration import load_calibration_matrices
from core.t3p_reader import load_advacam_t3p, selected_acquisitions
from core.charge_sharing import cluster_charge_sharing
from analysis.port_diagnostics import PortROIs, PortAccumulator, membership_map
from analysis.localization_diagnostics import LocalizationConfig, LocalizationAccumulator
from analysis.port_occupancy import occupancy_counts, _occupancy_row
from analysis.window_sensitivity import _verify_nominal, _signature

SCOPES = ('P1','P2','P3','P4','P5','P6','union')
POPS = ('all','export')

@dataclass(frozen=True)
class ROISizeConfig:
    start_s: float
    end_s: float
    energy_min_keV: float
    energy_max_keV: float
    sizes: tuple = (2,4,6)
    margins_keV: tuple = (0.,.1,.5,1.)
    integration_windows_ns: tuple = (10.4,20.,50.,100.,200.)
    phase: float = 0.
    energy_bin_keV: float = 1.
    energy_plot_max_keV: float = 80.
    layout: int = 0
    ports: tuple = (1,2,3,4,5,6)

    def validate(self, rois):
        if rois is None or self.layout not in (0,1): raise ValueError('Load a port ROI JSON and choose a layout.')
        v=(self.start_s,self.end_s,self.energy_min_keV,self.energy_max_keV,self.phase,self.energy_bin_keV,self.energy_plot_max_keV)
        if not all(np.isfinite(v)) or not (self.start_s<self.end_s and self.energy_min_keV<self.energy_max_keV and 0<=self.phase<1 and self.energy_bin_keV>0 and self.energy_plot_max_keV>0): raise ValueError('Invalid cuts, phase or spectrum settings.')
        n=self.energy_plot_max_keV/self.energy_bin_keV
        if not np.isfinite(n) or not 1<=n<=2000 or abs(n-round(n))>1e-8: raise ValueError('Spectrum range must have 1–2000 complete bins.')
        if not self.sizes or any(type(s) is not int or s<=0 or s%2 or s>256 for s in self.sizes): raise ValueError('Use positive even integer square sizes (up to 256).')
        sizes=tuple(sorted(set(self.sizes)|{4}))
        if len(sizes)>12: raise ValueError('At most 12 aperture sizes, including nominal.')
        margins=tuple(sorted(set(map(float,self.margins_keV))|{0.}))
        if len(margins)>32 or any(not np.isfinite(e) or e<0 for e in margins): raise ValueError('Use up to 32 nonnegative finite margins.')
        widths=tuple(sorted(set(map(float,self.integration_windows_ns))))
        if not widths or len(widths)>30 or any(not np.isfinite(w) or w<=0 for w in widths): raise ValueError('Use 1–30 positive finite integration windows.')
        if not self.ports or any(p not in range(1,7) or rois.sets[self.layout][p-1] is None for p in self.ports): raise ValueError('Select at least one defined port for the union.')
        derived={s:resize_layout(rois,self.layout,s) for s in sizes}
        return sizes,margins,widths,np.linspace(0,self.energy_plot_max_keV,round(n)+1),derived


def resize_layout(rois,layout,size):
    """Preserve exact center, original chip and disjointness; reject, never clip."""
    if type(size) is not int or size<=0 or size%2: raise ValueError('Square size must be positive and even.')
    regions=[]; occupied=np.zeros((256,512),bool)
    for p,b in enumerate(rois.sets[layout],1):
        if b is None: regions.append(None); continue
        x0,x1,y0,y1=b
        if x1-x0!=4 or y1-y0!=4: raise ValueError(f'P{p}: Phase 7 requires nominal 4 × 4 ROIs.')
        if x0//256!=(x1-1)//256: raise ValueError(f'P{p}: nominal ROI crosses chip boundary.')
        a=(x0+x1-size)//2; c=(y0+y1-size)//2; b2=a+size; d=c+size
        if not (0<=a<b2<=512 and 0<=c<d<=256 and a//256==x0//256==(b2-1)//256): raise ValueError(f'P{p}: {size} × {size} crosses detector or chip boundary.')
        if occupied[c:d,a:b2].any(): raise ValueError(f'P{p}: {size} × {size} overlaps another port.')
        occupied[c:d,a:b2]=True; regions.append((a,b2,c,d))
    # Only chosen source layout evaluated. Duplicate it for existing 12-bit observer;
    # do not add the duplicate layout to results. Source hash is recorded separately.
    regions=tuple(regions)
    return PortROIs(rois.path,rois.sha256,True,regions,regions)


def _empty(ne,nw):
    return dict(count=np.zeros((2,7),np.int64),valid=np.zeros((2,7),np.int64),spectrum=np.zeros((2,7,ne),np.int64),
                under=np.zeros((2,7),np.int64),over=np.zeros((2,7),np.int64),exposure=np.zeros(2),
                exposure_count=np.zeros((2,7),np.int64),known=np.zeros(2,np.int64),occupancy=np.zeros((2,7,nw,5),np.int64))


def summarize(result,offset,start,end,known,cfg,widths,edges,masks):
    x,y,t,e,_,_,bad,_,_=result[:9]; t=t+offset
    if np.any(t[1:]<t[:-1]):
        order=np.argsort(t,kind='mergesort'); x,y,t,e,bad=(a[order] for a in (x,y,t,e,bad))
    state=_empty(len(edges)-1,len(widths)); bits=np.empty(len(t),np.uint16)
    for lo in range(0,len(t),1_000_000):
        sl=slice(lo,lo+1_000_000); bits[sl]=masks[y[sl].astype(np.int64),x[sl].astype(np.int64)]
    valid=(bad==0)&np.isfinite(e)
    selected=valid&(t>=cfg.start_s)&(t<=cfg.end_s)&(e>=cfg.energy_min_keV)&(e<=cfg.energy_max_keV)
    union=sum(1<<(p-1) for p in set(cfg.ports)); flags=[1<<p for p in range(6)]+[union]
    for pop in range(2):
        a,b=(start,end) if pop==0 else (max(start,cfg.start_s),min(end,cfg.end_s))
        has_exposure=known and b>a
        if has_exposure: state['exposure'][pop]=b-a; state['known'][pop]=1
        for j,flag in enumerate(flags):
            sel=(bits&flag)!=0
            if pop: sel &= selected
            state['count'][pop,j]=np.count_nonzero(sel)
            ee=e[sel&valid]; state['valid'][pop,j]=len(ee)
            state['spectrum'][pop,j]=np.histogram(ee,edges)[0]
            state['under'][pop,j]=np.count_nonzero(ee<edges[0]); state['over'][pop,j]=np.count_nonzero(ee>edges[-1]); del ee
            if has_exposure:
                ts=t[sel]; lo=np.searchsorted(ts,a,'left'); hi=np.searchsorted(ts,b,'left')
                state['exposure_count'][pop,j]=hi-lo
                for k,w in enumerate(widths): state['occupancy'][pop,j,k]=occupancy_counts(ts,a,b,w,cfg.phase)
    return state


def _pack(state,acc,margins,widths,regions):
    result={}
    for p,name in enumerate(POPS):
        duration=float(state['exposure'][p]); known=int(state['known'][p]); scopes={}
        ambiguity=[acc.rows(p,0,k) for k in range(len(margins))]
        for j,label in enumerate(SCOPES):
            if j<6 and regions[j] is None: scopes[label]=None; continue
            count=int(state['count'][p,j]); measured=int(state['exposure_count'][p,j]); valid=int(state['valid'][p,j])
            rows=None if j==6 else [dict(margin_keV=m,**r[j]) for m,r in zip(margins,ambiguity)]
            if rows is not None and any(q['nominal_inside']!=count for q in rows): raise ValueError('Nominal aperture counts disagree with boundary observer.')
            spectrum=state['spectrum'][p,j].tolist(); under=int(state['under'][p,j]); over=int(state['over'][p,j])
            if sum(spectrum)+under+over!=valid: raise ValueError('Spectrum count conservation failed.')
            scopes[label]=dict(count=count,valid_energy=valid,spectrum=spectrum,energy_underflow=under,energy_overflow=over,
                exposure_count=measured,rate_hz=measured/duration if duration else None,
                occupancy=[dict(window_ns=w,**_occupancy_row(state['occupancy'][p,j,k])) for k,w in enumerate(widths)] if known else None,
                boundary_ambiguity=rows)
        result[name]=dict(exposure_s=duration,exposure_acquisitions=known,scopes=scopes)
    return result


def roi_size_report(data,cfg,rois,acquisitions=None,progress=None):
    sizes,margins,widths,edges,derived=cfg.validate(rois)
    ids=tuple(range(len(data.t3p_files))) if acquisitions is None else tuple(sorted(set(acquisitions)))
    if not ids or any(i not in range(len(data.t3p_files)) for i in ids) or data.acquisition_index is None: raise ValueError('Invalid acquisition selection or missing production indices.')
    if sha256_file(data.calibration_file)!=data.calibration_sha256: raise ValueError('Calibration XML changed since reconstruction.')
    calibration=load_calibration_matrices(data.calibration_file)
    rows=selected_acquisitions(data.source_folder,data.t3p_files,timeline_mode=data.timeline_mode)
    if [str(Path(r['path']).resolve()) for r in rows]!=[str(Path(p).resolve()) for p in data.t3p_files]: raise ValueError('Acquisition order changed.')
    totals={s:_empty(len(edges)-1,len(widths)) for s in sizes}
    accs={s:PortAccumulator(derived[s],margins) for s in sizes}; signatures={}; audit=[]
    for i in ids:
        row=rows[i]; meta=data.acquisition_metadata[i]; path=row['path']; sig=_signature(path); signatures[path]=sig
        duration=float(row['duration']) if row['duration'] is not None else None
        if (row['offset_s']!=meta['offset_s'] or duration!=meta['configured_duration_s'] or row['threshold_keV']!=meta['threshold_keV'] or row['fields']!=meta['metadata'] or sig[0]!=meta['diagnostics']['file_size_bytes']): raise ValueError(f'Acquisition metadata or file size changed: {Path(path).name}.')
        if progress: progress(f'ROI sweep: reading {Path(path).name}…')
        t,tot,idx,diagnostics=load_advacam_t3p(path,duration,clip_to_duration=data.timeline_mode=='contiguous')
        if diagnostics['valid_pixel_records']!=meta['diagnostics']['valid_pixel_records']: raise ValueError('Raw record count changed.')
        start=float(data.active_window_starts_s[i]); end=float(data.active_window_ends_s[i]); offset=row['offset_s']
        if duration is not None and (start!=offset or end!=offset+duration): raise ValueError('Active exposure differs from production.')
        entry=dict(acquisition_index=i,filename=Path(path).name,raw_hits=len(t),offset_s=offset,configured_duration_s=duration,source_size_bytes=sig[0],source_mtime_ns=sig[1],results=[])
        for s in (4,)+tuple(s for s in sizes if s!=4):
            if progress: progress(f'{Path(path).name}: {s} × {s} aperture diagnostics at fixed {data.charge_window_ns:g} ns…')
            # Coarse unused global histograms minimize memory. Port thresholds remain exact.
            loc=LocalizationAccumulator(LocalizationConfig(cfg.start_s,cfg.end_s,cfg.energy_min_keV,cfg.energy_max_keV,
                thresholds_keV=margins,margin_bin_keV=60.,margin_max_keV=60.,map_threshold_keV=0.,fraction_bins=1,port_rois=derived[s]))
            result=cluster_charge_sharing(t,tot,idx,*calibration,data.charge_window_ns*1e-9,data.maximum_span_ns*1e-9,cpu_workers=data.cpu_workers,
                    fallback_threshold_keV=row['threshold_keV'] if data.skirt_threshold_fallback_applied else 0.,nominal_threshold_keV=row['threshold_keV'],
                    localization=loc,diagnostic_offset_s=offset,diagnostic_acquisition_index=i)
            _verify_nominal(data,result,i,offset)
            state=summarize(result,offset,start,end,duration is not None,cfg,widths,edges,loc.ports.masks)
            for k in state: totals[s][k]+=state[k]
            for dst,src in zip(accs[s].state,loc.ports.state): dst+=src
            entry['results'].append(dict(size=s,nominal_verified=True,populations=_pack(state,loc.ports,margins,widths,derived[s].out)))
            del loc,result,state
        del t,tot,idx
        entry['results'].sort(key=lambda q:q['size']); audit.append(entry)
    if (any(_signature(p)!=s for p,s in signatures.items()) or sha256_file(data.calibration_file)!=data.calibration_sha256 or selected_acquisitions(data.source_folder,data.t3p_files,timeline_mode=data.timeline_mode)!=rows): raise ValueError('Inputs changed during sweep; report discarded.')
    result=[dict(size=s,is_nominal=s==4,bounds=derived[s].out,populations=_pack(totals[s],accs[s],margins,widths,derived[s].out)) for s in sizes]
    baseline=next(q for q in result if q['is_nominal'])
    for q in result:
        for name,pop in q['populations'].items():
            for label,r in pop['scopes'].items():
                if r is not None:
                    n=baseline['populations'][name]['scopes'][label]['count']; r['relative_count_percent']=100*r['count']/n if n else None
    return dict(version=1,phase=7,settings=asdict(cfg),nominal_size=4,layout=('out','in')[cfg.layout],source_roi=rois.metadata(),margins_keV=list(margins),integration_windows_ns=list(widths),energy_edges_keV=edges.tolist(),
        calibration_sha256=data.calibration_sha256,calibration_file=data.calibration_file,charge_window_ns=data.charge_window_ns,maximum_span_ns=data.maximum_span_ns,timeline_mode=data.timeline_mode,threshold_fallback=data.skirt_threshold_fallback_applied,cpu_workers=data.cpu_workers,results=result,acquisitions=audit,
        notes=['All sizes preserve the exact center of each nominal 4 × 4 aperture. Invalid overlapping, out-of-detector or cross-chip apertures are rejected. Only the selected source ROI layout is evaluated.',
               'All per-port counts and selected-port union count refer to nominal maximum-energy positions. Boundary ambiguity and strict/inclusive count sensitivity are per port, not the union. Unusable clusters remain fixed in nominal count intervals.',
               'All includes failed-energy clusters; spectra require zero unresolved calibration failures and finite energy. Export uses inclusive current time/energy cuts and valid energy.',
               'Rates use only half-open configured exposure (clipped by time cut for export), excluding acquisitions with missing exposure. Counts may include events outside those intervals; exposure_count and exposure_acquisitions document rate coverage.',
               'Occupancy uses nominal membership only, full nonoverlapping half-open bins per acquisition, same fractional phase, pooled by summing window counts. Missing exposure omitted. No automatic change to the nominal data.',
               'Each aperture size is evaluated with the unchanged reconstruction and port observer; all nine nominal event arrays must match. Source files checked by metadata, size and stability, not historical raw-file hash.',
               'Aperture changes select a different physical photon population, including background. Changes in rate or occupancy do not by themselves demonstrate localization error or PNR failure.'] )


def save_report(path,report):
    with open(path,'w',encoding='utf-8') as f: json.dump(report,f,indent=2,allow_nan=False)
