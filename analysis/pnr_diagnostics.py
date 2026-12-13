"""Phase 4: read-only diagnostics of potentially merged reconstructed photons.

Only already reconstructed photon arrays are needed, except repeat-hit counts
which reuse the exact Phase 1 observer. No claim of true incident photon rate,
merging probability or loss correction is made. Model: independently arriving
stationary Poisson streams of representative-pixel events, per acquisition.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass
import json
import numpy as np
from numba import njit
from analysis.localization_diagnostics import GROUPS, REPEAT, EXTRA, ALL
from analysis.port_diagnostics import membership_map, WIDTH, HEIGHT

POPULATIONS = ('All reconstructed clusters', 'Current export selection')
FIELDS = ('clusters', 'valid_energy', 'high_energy', 'energy_underflow',
          'energy_overflow', 'invalid_span', 'span_overflow', 'outside_exposure')
N, VALID, HIGH, UNDER, OVER, BADSPAN, SPANOVER, OUTSIDE = range(len(FIELDS))

@dataclass(frozen=True)
class PNRConfig:
    start_s: float
    end_s: float
    energy_min_keV: float
    energy_max_keV: float
    high_energy_keV: float = 39.75
    energy_bin_keV: float = 1.
    energy_max_plot_keV: float = 80.
    span_bin_ns: float = 5.
    span_max_plot_ns: float = 250.
    coincidence_window_ns: float = 190.

    def validate(self):
        if not all(np.isfinite(v) for v in asdict(self).values()):
            raise ValueError('PNR: all parameters must be finite.')
        if self.end_s <= self.start_s or self.energy_max_keV <= self.energy_min_keV:
            raise ValueError('PNR: increasing time and energy cuts required.')
        if min(self.high_energy_keV,self.energy_bin_keV,self.energy_max_plot_keV,
               self.span_bin_ns,self.span_max_plot_ns,self.coincidence_window_ns)<=0:
            raise ValueError('PNR: positive thresholds, widths and ranges required.')
        for limit,step in ((self.energy_max_plot_keV,self.energy_bin_keV),(self.span_max_plot_ns,self.span_bin_ns)):
            ratio=limit/step
            if not np.isfinite(ratio) or not 1<=ratio<=2000 or abs(ratio-round(ratio))>1e-8:
                raise ValueError('PNR: each plot range must contain 1–2000 complete bins.')
        if round(self.energy_max_plot_keV/self.energy_bin_keV)*round(self.span_max_plot_ns/self.span_bin_ns)>500_000:
            raise ValueError('PNR: energy/span histogram exceeds 500,000 bins; use coarser bins.')

    @property
    def energy_edges(self):
        return np.linspace(0,self.energy_max_plot_keV,round(self.energy_max_plot_keV/self.energy_bin_keV)+1)

    @property
    def span_edges(self):
        return np.linspace(0,self.span_max_plot_ns,round(self.span_max_plot_ns/self.span_bin_ns)+1)


def _state(cfg):
    ne,ns=len(cfg.energy_edges)-1,len(cfg.span_edges)-1
    return (np.zeros((2,5,len(FIELDS)),np.int64),np.zeros((2,5,ne),np.int64),
            np.zeros((2,ns,ne),np.int64),np.zeros((2,HEIGHT,WIDTH),np.int64),
            np.zeros((2,HEIGHT,WIDTH),np.int64),np.zeros((2,12,3),np.int64))

@njit(cache=True,nogil=True)
def _observe(state, x,y,t,e,sizes,bad,spans,ids,acq,lo,hi,params,ee,se,masks):
    totals,by_size,by_span,counts,high_map,ports=state
    for i in range(len(t)):
        if ids[i]!=acq:
            continue
        g=min(int(sizes[i]),5)-1
        if g<0:
            raise ValueError('Invalid cluster size')
        xi,yi=int(x[i]),int(y[i])
        if not (0<=xi<WIDTH and 0<=yi<HEIGHT):
            raise ValueError('Invalid detector coordinate')
        valid=bad[i]==0 and np.isfinite(e[i])
        high=valid and e[i]>=params[4]
        selected=valid and params[0]<=t[i]<=params[1] and params[2]<=e[i]<=params[3]
        bits=int(masks[yi,xi]); outside=not (lo<=t[i]<=hi)
        for p in range(2):
            if p==1 and not selected: continue
            totals[p,g,N]+=1; counts[p,yi,xi]+=1
            totals[p,g,OUTSIDE]+=int(outside)
            if high: high_map[p,yi,xi]+=1
            if bits:
                for bit in range(12):
                    if bits & (1<<bit):
                        ports[p,bit,0]+=1; ports[p,bit,1]+=int(valid); ports[p,bit,2]+=int(high)
            if not valid: continue
            totals[p,g,VALID]+=1; totals[p,g,HIGH]+=int(high)
            if not np.isfinite(spans[i]) or spans[i]<0:
                totals[p,g,BADSPAN]+=1
            elif spans[i]>se[-1]:
                totals[p,g,SPANOVER]+=1
            if e[i]<ee[0]: totals[p,g,UNDER]+=1; continue
            if e[i]>ee[-1]: totals[p,g,OVER]+=1; continue
            j=min(len(ee)-2,np.searchsorted(ee,e[i],side='right')-1)
            by_size[p,g,j]+=1
            if not np.isfinite(spans[i]) or spans[i]<0 or spans[i]>se[-1]: continue
            k=min(len(se)-2,np.searchsorted(se,spans[i],side='right')-1)
            by_span[p,k,j]+=1


def neighbor_rates(r):
    """Sum eight distinct adjacent representative-pixel rates, same chip only."""
    r=np.asarray(r,dtype=np.float64)
    if r.shape!=(HEIGHT,WIDTH) or np.any(~np.isfinite(r)) or np.any(r<0):
        raise ValueError('Expected finite nonnegative 256×512 rate map.')
    result=np.zeros_like(r)
    for x0 in (0,256):
        chip=r[:,x0:x0+256]; pad=np.pad(chip,1)
        for dy in (-1,0,1):
            for dx in (-1,0,1):
                if dx or dy: result[:,x0:x0+256]+=pad[1+dy:1+dy+HEIGHT,1+dx:1+dx+256]
    return result


def model_maps(counts, duration, window_ns):
    """Expected forward pairs and initiators with >=1 adjacent event.

    Directed forward pairs count each chronological pair once (not /2).
    Initiator probabilities refer to this proxy model, NOT actual merging.
    """
    if not np.isfinite(duration) or duration<=0:
        raise ValueError('Positive known exposure required.')
    r=counts/duration; mu=neighbor_rates(r)*window_ns*1e-9
    return counts*mu, counts*(-np.expm1(-mu))


def _stats(totals):
    return [{**dict(zip(FIELDS,map(int,row))), 'group':label,
             'high_fraction_of_valid':float(row[HIGH]/row[VALID]) if row[VALID] else None}
            for label,row in zip(GROUPS,totals)]


def _model_row(n,pairs,initiators,exposure):
    return dict(modelled_events=int(n),modelled_exposure_s=float(exposure),
                expected_forward_neighbor_pairs=float(pairs),
                expected_events_with_neighbor=float(initiators),
                forward_pairs_per_event=float(pairs/n) if n else None,
                probability_forward_neighbor=float(initiators/n) if n else None)


def _repeats(data, ids, cfg):
    audit=getattr(data,'localization',None)
    if audit is None: return [None,None]
    by_id={a['acquisition_index']:np.asarray(a['totals']) for a in audit.acquisitions}
    if any(i not in by_id for i in ids): return [None,None]
    totals=sum((by_id[i] for i in ids),np.zeros_like(audit.state[0]))
    matched=audit.config.matches_selection(cfg.start_s,cfg.end_s,cfg.energy_min_keV,cfg.energy_max_keV)
    return [[dict(group=g,clusters=int(row[ALL]),repeated_pixel_clusters=int(row[REPEAT]),extra_repeated_hits=int(row[EXTRA]))
             for g,row in zip(GROUPS,totals[p])] if p==0 or matched else None for p in range(2)]


def pnr_report(data,cfg,acquisitions=None,rois=None,progress=None):
    cfg.validate()
    n=len(data.active_window_starts_s)
    ids=tuple(range(n)) if acquisitions is None else tuple(sorted(set(acquisitions)))
    if not ids or any(type(i) not in (int,np.int64,np.int32) or not 0<=i<n for i in ids):
        raise ValueError('Select valid acquisitions.')
    if data.acquisition_index is None: raise ValueError('Acquisition labels required.')
    if rois is None:
        rois=getattr(getattr(getattr(data,'localization',None),'ports',None),'rois',None)
    masks=membership_map(rois) if rois is not None else np.zeros((HEIGHT,WIDTH),np.uint16)
    aggregate=_state(cfg); pair_maps=np.zeros_like(aggregate[3],dtype=float); initiator_maps=np.zeros_like(pair_maps)
    model_counts=np.zeros_like(aggregate[3]); exposure=np.zeros(2); valid_acqs=[[],[]]; per_acq=[]
    params=np.array([cfg.start_s,cfg.end_s,cfg.energy_min_keV,cfg.energy_max_keV,cfg.high_energy_keV])
    ee,se=cfg.energy_edges,cfg.span_edges
    columns=(data.x,data.y,data.toa_s,data.energy_keV,data.cluster_size,data.bad_energy_pixels,data.cluster_span_ns,data.acquisition_index)
    # Bounded scratch; no additional per-event arrays. Chunk over existing data.
    for i in ids:
        if progress: progress(f'PNR diagnostics: acquisition {i+1}…')
        state=_state(cfg); lo=float(data.active_window_starts_s[i]); hi=float(data.active_window_ends_s[i])
        for start in range(0,len(data.toa_s),500_000):
            sl=slice(start,start+500_000)
            _observe(state,*(c[sl] for c in columns),i,lo,hi,params,ee,se,masks)
        for a,b in zip(aggregate,state): a+=b
        populations=[]
        for p in range(2):
            duration=max(0.,hi-lo) if p==0 else max(0.,min(hi,cfg.end_s)-max(lo,cfg.start_s))
            metadata=data.acquisition_metadata[i] if i<len(data.acquisition_metadata) else {}
            known=metadata.get('configured_duration_s') is not None
            outside=int(state[0][p,:,OUTSIDE].sum())
            reason=None
            if not known: reason='Configured acquisition duration unavailable.'
            elif not np.isfinite(duration) or duration<=0: reason='No positive exposure in selection.'
            elif outside: reason='Events outside stated active exposure; model omitted.'
            if reason is None:
                pairs,initiators=model_maps(state[3][p],duration,cfg.coincidence_window_ns)
                model_counts[p]+=state[3][p]; pair_maps[p]+=pairs; initiator_maps[p]+=initiators; exposure[p]+=duration; valid_acqs[p].append(int(i))
                model=_model_row(state[3][p].sum(),pairs.sum(),initiators.sum(),duration)
            else: model=None
            populations.append(dict(population=POPULATIONS[p],groups=_stats(state[0][p]),
                                    exposure_s=duration if np.isfinite(duration) else None,model=model,model_omitted_reason=reason))
        per_acq.append(dict(acquisition=int(i),filename=str(data.t3p_files[i]),populations=populations))
    totals,by_size,by_span,counts,high_map,ports=aggregate
    repeat=_repeats(data,ids,cfg); pops=[]
    for p in range(2):
        region_rows=[]
        if rois is not None:
            for layout,regions in enumerate(rois.sets):
                for j,b in enumerate(regions):
                    if b is None: continue
                    x0,x1,y0,y1=b; sl=np.s_[y0:y1,x0:x1]
                    count,valid,high=map(int,ports[p,6*layout+j])
                    region_rows.append(dict(layout=('out','in')[layout],port=j+1,clusters=count,valid_energy=valid,high_energy=high,
                        high_fraction_of_valid=high/valid if valid else None,
                        detected_rate_hz=float(model_counts[p][sl].sum()/exposure[p]) if exposure[p]>0 else None,
                        model=_model_row(model_counts[p][sl].sum(),pair_maps[p][sl].sum(),initiator_maps[p][sl].sum(),exposure[p]) if exposure[p]>0 else None))
        pops.append(dict(population=POPULATIONS[p],groups=_stats(totals[p]),repeated_pixels=repeat[p],ports=region_rows,
            model_acquisitions=valid_acqs[p],model=_model_row(model_counts[p].sum(),pair_maps[p].sum(),initiator_maps[p].sum(),exposure[p]) if exposure[p]>0 else None,
            energy_by_size=by_size[p],energy_by_span=by_span[p],counts_map=counts[p],high_energy_map=high_map[p],
            detected_rate_map=model_counts[p]/exposure[p] if exposure[p]>0 else None,expected_pairs_map=pair_maps[p] if exposure[p]>0 else None))
    return dict(phase=4,settings=asdict(cfg),calibration_sha256=data.calibration_sha256,charge_window_ns=float(data.charge_window_ns),maximum_span_ns=float(data.maximum_span_ns),
        roi_definitions=rois.metadata() if rois is not None else None,acquisitions=per_acq,energy_edges_keV=ee,span_edges_ns=se,populations=pops,
        warnings=['High energy, large clusters, long spans and repeated hits are flags, not proof of multiple incident photons.',
                  'Energy histograms use finite energies with zero unresolved calibration failures; final edges inclusive. High threshold is inclusive and independent of plot range.',
                  'Rate model uses measured reconstructed representative-pixel event rates, not incident photon or raw hit rates. All eight distinct same-chip neighbors, forward time window, stationary independent Poisson arrivals per acquisition.',
                  'No same-pixel dead time, multi-pixel footprint, synchrotron bunching, finite-window edge correction or already merged/missed photons are modelled. Expected pairs are not measured lost photons or a bound. Selected rates are additionally conditioned on cuts; use all-population results to inspect broader collision risk.',
                  'Port model assigns the initiating event to its nominal ROI, including neighbors outside that ROI. In/out layouts are alternatives, not added. Rates pooled by exposure only over modelled acquisitions.',
                  'Repeated-hit counts come from Phase 1 capture, not reconstructed cluster sizes; current selected counts available only when cuts match capture. No per-port repeated-hit counts are inferred.'])


def save_report(path,report):
    def convert(v):
        if isinstance(v,np.ndarray): return v.tolist()
        if isinstance(v,np.generic): return v.item()
        raise TypeError(type(v).__name__)
    with open(path,'w',encoding='utf-8') as f: json.dump(report,f,indent=2,allow_nan=False,default=convert)
