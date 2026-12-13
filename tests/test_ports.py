"""Phase 2: compiled observer, independent reference and regression checks."""
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from core.charge_sharing import _cluster_calibrated, cluster_charge_sharing
from analysis.localization_diagnostics import LocalizationAccumulator, LocalizationConfig, new_state
from analysis.port_diagnostics import load_port_rois, membership_map, new_port_state


def roi_file(tmp, shared=False):
    out = [[10,14,10,14], [20,24,20,24], None,None,None,[468,472,196,200]]
    inside = out if shared else [[11,15,10,14], [20,24,20,24], None,None,None,[468,472,196,200]]
    path=Path(tmp)/'rois.json'
    path.write_text(json.dumps(dict(format='IFM port ROIs',version=1,geometry=[512,256],shared=shared,rois={'out':out,'in':inside})))
    return path


def run_cases(cases, config, offset=0., observe=True):
    pos=[]; en=[]; times=[]
    for j,(p,e) in enumerate(cases):
        pos.extend(p); en.extend(e); times.extend(j*1e-5+np.arange(len(p))*1e-9)
    x,y=np.array(pos,dtype=float).T.copy(); e=np.array(en,dtype=float); t=np.array(times)
    n=len(t); tot=np.ones(n); chips=(x//256).astype(np.int32)
    geom=np.ones(n,dtype=bool); valid=np.isfinite(e)
    out=tuple(np.empty(n,dtype=d) for d in (np.float64,)*5+(np.int32,np.int32,np.float64,np.int16))
    state=new_state(config); ps=new_port_state(config.thresholds)
    opt=(None,None,None,state,config.thresholds,config.margin_edges,config.parameters(offset),ps,membership_map(config.port_rois)) if observe else ()
    written,rejected=_cluster_calibrated(t,tot,x,y,e,chips,geom,valid,190e-9,250e-9,*out,*opt)
    return tuple(a[:written] for a in out),rejected,state,ps


class PortTests(unittest.TestCase):
    def test_parser(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=roi_file(tmp); r=load_port_rois(path); m=membership_map(r)
            self.assertEqual(int(m[10,10]),1); self.assertEqual(int(m[10,11]),65)
            self.assertEqual(int(m[10,14]),64); self.assertEqual(int(m[14,11]),0)
            self.assertEqual(int(m[196,468]),(1<<5)|(1<<11)); self.assertEqual(int(m[196,472]),0)
            original=json.loads(path.read_text())
            for bad in ('version','geometry','bool_bound','overlap','shared','empty'):
                p=json.loads(json.dumps(original))
                if bad=='version': p['version']=2
                elif bad=='geometry': p['geometry']=[256,512]
                elif bad=='bool_bound': p['rois']['out'][0][0]=True
                elif bad=='overlap': p['rois']['out'][1]=[13,15,13,15]
                elif bad=='shared': p['shared']=True
                else: p['rois']['in']=p['rois']['out']=[None]*6
                path.write_text(json.dumps(p))
                with self.assertRaises(ValueError): load_port_rois(path)

    def test_boundary_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=load_port_rois(roi_file(tmp)); config=LocalizationConfig(start_s=10,end_s=11,energy_min_keV=20,energy_max_keV=30,port_rois=r)
            cases=[
              ([(13,11),(14,11)],[11.5,11.5]),
              ([(14,11),(13,11)],[11.5,11.5]),
              ([(13,11),(14,11)],[12.,11.75]),
              ([(12,11),(13,11)],[11.5,11.5]),
              ([(16,11),(17,11)],[11.5,11.5]),
              ([(13,11),(13,12),(14,12),(14,11)],[6.9,6.8,6.7,6.9]),
              ([(13,11),(14,11),(13,11)],[12.,11.,12.]),
              ([(13,11),(14,11)],[np.nan,12.]),
              ([(13,11)],[23.]),
              ([(468,196),(467,196)],[12.,12.]),
              ([(13,11),(14,11)],[12.,11.5]),
            ]
            base,br,_,_=run_cases(cases,config,10.,False)
            out,rr,loc,ps=run_cases(cases,config,10.)
            self.assertEqual(rr,br); self.assertEqual(len(out[0]),len(cases))
            for a,b in zip(base,out): np.testing.assert_array_equal(a,b)
            acc=LocalizationAccumulator(config); acc.merge_acquisition([loc],0); acc.ports.merge_acquisition([ps],0)
            for population in range(2):
                for layout,regions in enumerate(r.sets):
                    for k,eps in enumerate(config.thresholds):
                        for bounds,row in zip(regions,acc.ports.rows(population,layout,k)):
                            if bounds is None:
                                self.assertFalse(row['defined']); continue
                            x0,x1,y0,y1=bounds
                            def inside(p): return x0<=p[0]<x1 and y0<=p[1]<y1
                            nominal=touch=unknown=ain=aout=0
                            for i,(p,e) in enumerate(cases):
                                usable=bool(np.isfinite(e).all())
                                if population and (not usable or not 20<=sum(e)<=30): continue
                                n=inside((out[0][i],out[1][i])); hits=[inside(z) for z in p]; nominal+=n; touch+=any(hits)
                                if not usable: unknown+=any(hits); continue
                                cand=[h for h,v in zip(hits,e) if max(e)-v<=eps]
                                if n and not all(cand): ain+=1
                                if not n and any(cand): aout+=1
                            self.assertEqual((row['nominal_inside'],row['touching'],row['unusable_touching'],row['inside_to_outside'],row['outside_to_inside']),(nominal,touch,unknown,ain,aout),(population,layout,k,row))
            self.assertEqual(acc.ports.rows(1,0,0)[0]['exact_boundary_ties'],3)
            self.assertEqual(acc.ports.rows(1,1,0)[0]['exact_boundary_ties'],0)
            p=Path(tmp)/'report.json'; acc.ports.save_report(p,acc)
            report=json.loads(p.read_text()); self.assertEqual(report['source']['rois']['out'][0],[10,14,10,14]); self.assertEqual(report['phase'],2)

    def test_parallel_wrapper(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=load_port_rois(roi_file(tmp,True)); cfg=LocalizationConfig(end_s=1.,port_rois=r)
            n=200002; times=(np.arange(n)//2)*1e-6+(np.arange(n)%2)*1e-9
            idx=np.tile(np.array([13*256+244,14*256+244],dtype=np.uint32),n//2)
            a=np.ones(131072); z=np.zeros_like(a); tot=np.full(n,12.)
            args=(times,tot,idx,a,z,z,z,190e-9,250e-9)
            base=cluster_charge_sharing(*args,cpu_workers=2)
            from dataclasses import replace
            from analysis.timing_diagnostics import PhotonTimingAccumulator, PhotonTimingConfig
            timing_cfg=PhotonTimingConfig(start_s=0.,end_s=1.,energy_min_keV=0.,energy_max_keV=60.,energy_edges_keV=(0.,60.),histogram_step_ns=1.5625,min_clusters_per_bin=2)
            phase1=LocalizationAccumulator(replace(cfg,port_rois=None))
            timing1=PhotonTimingAccumulator(timing_cfg,250.)
            observed1=cluster_charge_sharing(*args,cpu_workers=2,localization=phase1,photon_timing=timing1)
            acc=LocalizationAccumulator(cfg)
            timing2=PhotonTimingAccumulator(timing_cfg,250.)
            actual=cluster_charge_sharing(*args,cpu_workers=2,localization=acc,photon_timing=timing2)
            for x,y,z0 in zip(base,observed1,actual):
                np.testing.assert_array_equal(x,y)
                np.testing.assert_array_equal(x,z0)
            for x,y in zip(phase1.state,acc.state): np.testing.assert_array_equal(x,y)
            for x,y in zip(timing1.state,timing2.state): np.testing.assert_array_equal(x,y)
            self.assertEqual(acc.ports.rows(1,0,0)[0]['inside_to_outside'],n//2)
            self.assertEqual(acc.ports.rows(1,0,0),acc.ports.rows(1,1,0))
            self.assertEqual(len(acc.ports.acquisitions),1)

if __name__=='__main__': unittest.main()
