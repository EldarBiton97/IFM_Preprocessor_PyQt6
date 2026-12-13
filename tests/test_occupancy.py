"""Phase 3 sparse membership and occupancy regression."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from dataclasses import replace
import numpy as np
from analysis.localization_diagnostics import LocalizationAccumulator, LocalizationConfig, new_state
from analysis.port_diagnostics import load_port_rois,membership_map,new_port_state
from analysis.port_occupancy import (OccupancyCapture,new_records,occupancy_counts,sensitivity_report,save_report)
from core.charge_sharing import _cluster_calibrated,cluster_charge_sharing
from test_ports import roi_file


def fake_data(audit, outputs, starts, ends):
    arrays=[np.concatenate([o[k] for o in outputs]) for k in range(9)]
    ids=np.concatenate([np.full(len(o[0]),i,dtype=np.uint32) for i,o in enumerate(outputs)])
    order=np.argsort(arrays[2],kind='stable')
    arrays=[a[order] for a in arrays]
    return SimpleNamespace(x=arrays[0],y=arrays[1],toa_s=arrays[2],energy_keV=arrays[3],bad_energy_pixels=arrays[6],
        acquisition_index=ids[order],localization=audit,active_window_starts_s=np.asarray(starts),active_window_ends_s=np.asarray(ends),
        t3p_files=[f'acq{i}.t3p' for i in range(len(outputs))],acquisition_metadata=[dict(configured_duration_s=b-a) for a,b in zip(starts,ends)],calibration_sha256='synthetic',charge_window_ns=190.,maximum_span_ns=250.,timeline_mode='wall',skirt_threshold_fallback_applied=False)


def run_cases(cases,cfg,offset,acq):
    pos=[]; en=[]; times=[]
    for p,e,t in cases:
        pos.extend(p); en.extend(e); times.extend(t+np.arange(len(p))*1e-9)
    order=np.argsort(times,kind='stable'); x,y=np.array(pos,dtype=float).T[:,order].copy(); e=np.array(en,dtype=float)[order]; t=np.array(times)[order]
    n=len(t); tot=np.ones(n); chips=(x//256).astype(np.int32); geom=np.ones(n,dtype=bool); valid=np.isfinite(e)
    def outputs(): return tuple(np.empty(n,dtype=d) for d in (np.float64,)*5+(np.int32,np.int32,np.float64,np.int16))
    base=outputs(); count,rej=_cluster_calibrated(t,tot,x,y,e,chips,geom,valid,190e-9,250e-9,*base)
    out=outputs(); state=new_state(cfg); ps=new_port_state(cfg.thresholds); records=new_records()
    w,r=_cluster_calibrated(t,tot,x,y,e,chips,geom,valid,190e-9,250e-9,*out,None,None,None,state,cfg.thresholds,cfg.margin_edges,cfg.parameters(offset),ps,membership_map(cfg.port_rois),records,10000)
    assert w==count and r==rej and w==len(cases)
    for a,b in zip(base,out): np.testing.assert_array_equal(a[:w],b[:w])
    out=tuple(a[:w] for a in out); out[2][:]+=offset
    return out,state,ps,records

class OccupancyTests(unittest.TestCase):
    def test_full_bins(self):
        # Binary-exact durations avoid ambiguous decimal boundary rounding.
        width=2**-24; ns=width*1e9
        t=np.array([0.,width/2,width,2*width,2*width,2*width,4*width])
        np.testing.assert_array_equal(occupancy_counts(t,0.,4*width,ns),[1,1,1,1,6])
        np.testing.assert_array_equal(occupancy_counts(np.array([]),0.,4*width,ns),[4,0,0,0,0])
        np.testing.assert_array_equal(occupancy_counts(t,0.,width/2,ns),np.zeros(5))
        np.testing.assert_array_equal(occupancy_counts(t,0.,4*width,ns,.5),[1,0,1,1,5])

    def test_alternative_union_and_acquisitions(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=roi_file(tmp); p=json.loads(path.read_text()); p['rois']['out'][1]=[14,18,10,14]; p['rois']['in'][1]=[15,19,10,14]; path.write_text(json.dumps(p)); rois=load_port_rois(path)
            cfg=LocalizationConfig(start_s=0.,end_s=4e-6,energy_min_keV=20.,energy_max_keV=30.,port_rois=rois,capture_port_occupancy=True)
            cases=[ ([(13,11),(14,11)],[11.5,11.5],.01e-6), # between two ports in out, same port in in
                    ([(9,11),(10,11)],[12,11.8],.32e-6), # outside -> inside
                    ([(10,11),(9,11)],[12,11.8],.64e-6), # inside -> outside
                    ([(12,10),(13,10),(14,10),(13,11)],[6.,6.5,6.5,6.],.96e-6),
                    ([(12,11),(13,11)],[5.,5.],1.28e-6), # filtered
                    ([(12,11)],[24.],1.6e-6),
                    ([(468,196)],[24.],1.61e-6)] # simultaneous across chips
            acc=LocalizationAccumulator(cfg); outs=[]
            for a,offset in enumerate((0.,2e-6)):
                out,state,ps,records=run_cases(cases,cfg,offset,a); outs.append(out); acc.merge_acquisition([state],a); acc.ports.merge_acquisition([ps],a); acc.ports.occupancy.merge(a,[records],[len(out[0])])
            data=fake_data(acc,outs,[0.,2e-6],[2e-6,4e-6])
            for layout in (0,1):
                for eps in (0.,.01,.25,1.):
                    for ports in ((1,),(2,),(1,2),(1,2,6)):
                        def inside(p):
                            return any((b:=rois.sets[layout][j-1]) is not None and b[0]<=p[0]<b[1] and b[2]<=p[1]<b[3] for j in ports)
                        expected=[[],[],[]]
                        for a,out in enumerate(outs):
                            sub=[[],[],[]]
                            for i,(p,e,t) in enumerate(cases):
                                if not 20<=sum(e)<=30: continue
                                c=[inside(z) for z,v in zip(p,e) if max(e)-v<=eps]
                                n=inside((out[0][i],out[1][i]))
                                for j,s in enumerate((all(c),n,any(c))):
                                    if s: sub[j].append(out[2][i])
                            for j in range(3): expected[j].append(np.array(sub[j]))
                        report=sensitivity_report(data,layout,ports,eps,[20.,100.,500.])
                        for j,s in enumerate(('strict','nominal','inclusive')):
                            self.assertEqual(report['photon_counts'][s],sum(map(len,expected[j])),(layout,eps,ports,s))
                            for w in report['windows']:
                                # independent dense histogram, using same stated time-window convention
                                width=w['window_ns']*1e-9; full=np.zeros(5,dtype=np.int64)
                                for a,ts in enumerate(expected[j]):
                                    lo=a*2e-6; hi=lo+2e-6; edges=lo+np.arange(int(np.floor((hi-lo)/width))+2)*width; edges=edges[edges<=hi]; nb=len(edges)-1; bins=np.zeros(nb,np.int64)
                                    for t in ts:
                                        ix=int(np.searchsorted(edges,t,side='right')-1)
                                        if 0<=ix<nb: bins[ix]+=1
                                    full += [np.count_nonzero(bins==0),np.count_nonzero(bins==1),np.count_nonzero(bins==2),np.count_nonzero(bins>=3),sum(bins)]
                                self.assertEqual([w[s][k] for k in ('empty','single','double','three_or_more','photons')],full.tolist())
                        if len(ports)==1:
                            row=acc.ports.rows(1,layout,list(cfg.thresholds).index(eps))[ports[0]-1]
                            self.assertEqual([row['min_count'],row['nominal_inside'],row['max_count']],list(report['photon_counts'].values()))
            path=Path(tmp)/'report.json';save_report(path,report); self.assertEqual(json.loads(path.read_text())['phase'],3)
            one=sensitivity_report(data,0,(1,2),0.,[20.],acquisitions=(1,)); self.assertEqual(len(one['acquisitions']),1)

    def test_parallel_capture(self):
        with tempfile.TemporaryDirectory() as tmp:
            rois=load_port_rois(roi_file(tmp,True)); cfg=LocalizationConfig(end_s=1.,port_rois=rois,capture_port_occupancy=True)
            n=200002; times=(np.arange(n)//2)*1e-6+(np.arange(n)%2)*1e-9
            idx=np.tile(np.array([13*256+244,14*256+244],dtype=np.uint32),n//2)
            a=np.ones(131072); z=np.zeros_like(a); tot=np.full(n,12.);args=(times,tot,idx,a,z,z,z,190e-9,250e-9)
            base_acc=LocalizationAccumulator(replace(cfg,capture_port_occupancy=False)); base=cluster_charge_sharing(*args,cpu_workers=2,localization=base_acc)
            acc=LocalizationAccumulator(cfg); out=cluster_charge_sharing(*args,cpu_workers=2,localization=acc)
            for a,b in zip(base,out): np.testing.assert_array_equal(a,b)
            for a,b in zip(base_acc.state,acc.state): np.testing.assert_array_equal(a,b)
            for a,b in zip(base_acc.ports.state,acc.ports.state): np.testing.assert_array_equal(a,b)
            count,rows=acc.ports.occupancy.acquisitions[0];self.assertEqual(count,n//2); self.assertEqual(len(rows),n)
            np.testing.assert_array_equal(rows['ordinal'],np.repeat(np.arange(count),2))
            data=fake_data(acc,[out],[0.],[1.]);report=sensitivity_report(data,0,(1,),0.,[20.])
            self.assertEqual(report['photon_counts'],dict(strict=0,nominal=count,inclusive=count))

if __name__=='__main__':unittest.main()
