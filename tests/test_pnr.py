"""Phase 4: independent model, histogram and selection checks."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from dataclasses import replace
import numpy as np
from analysis.pnr_diagnostics import PNRConfig, pnr_report, model_maps, neighbor_rates, save_report
from analysis.localization_diagnostics import LocalizationConfig, LocalizationAccumulator
from analysis.port_diagnostics import load_port_rois
from test_localization import run_kernel
from test_ports import roi_file

class PNRTests(unittest.TestCase):
    def test_neighbor_model(self):
        r=np.zeros((256,512)); r[10,10]=5; r[10,11]=3; r[11,11]=2; r[10,255]=7; r[10,256]=13; r[0,0]=1
        ref=np.zeros_like(r)
        for y,x in zip(*np.nonzero(r)):
            for dy in (-1,0,1):
                for dx in (-1,0,1):
                    yy,xx=y+dy,x+dx
                    if (dx or dy) and 0<=yy<256 and 0<=xx<512 and xx//256==x//256: ref[yy,xx]+=r[y,x]
        np.testing.assert_array_equal(neighbor_rates(r),ref)
        T=4.; dt=190e-9; pairs,initiators=model_maps(r*T,T,190.)
        np.testing.assert_allclose(pairs,r*T*ref*dt,rtol=1e-14,atol=1e-16)
        np.testing.assert_allclose(initiators,r*T*(-np.expm1(-ref*dt)),rtol=1e-14,atol=1e-16)
        self.assertEqual(pairs[10,255],0.); self.assertEqual(pairs[10,256],0.); self.assertEqual(pairs[0,0],0.)

    def test_reconstructed_report(self):
        cases=[ ([(10,10),(11,10)],[17.,6.]), ([(10,10),(11,10),(10,10)],[15.,10.,15.]),
                ([(11,10)],[80.]), ([(11,10)],[81.]), ([(12,10),(13,10)],[np.nan,15.]),
                ([(14,10)],[22.]), ([(255,10)],[23.]), ([(256,10)],[24.]) ]
        cfg=PNRConfig(0.,1.0001,20.,30.,high_energy_keV=40.,span_bin_ns=5.)
        lc=LocalizationConfig(start_s=cfg.start_s,end_s=cfg.end_s,energy_min_keV=20.,energy_max_keV=30.)
        acc=LocalizationAccumulator(lc); outs=[]
        for a,off in enumerate((0.,1.)):
            pos=[]; e=[]; times=[]
            for j,(p,en) in enumerate(cases):
                pos.extend(p);e.extend(en); times.extend(j*1e-5+np.arange(len(en))*1e-9)
            o,_,state=run_kernel(pos,e,times,lc,off); self.assertEqual(len(o[0]),len(cases)); acc.merge_acquisition([state],a)
            o[2][:]+=off; outs.append(o)
        cols=[np.concatenate([o[k] for o in outs]) for k in range(9)]; idx=np.repeat(np.arange(2,dtype=np.uint32),len(cases))
        data=SimpleNamespace(x=cols[0],y=cols[1],toa_s=cols[2],energy_keV=cols[3],cluster_size=cols[5],bad_energy_pixels=cols[6],cluster_span_ns=cols[7],acquisition_index=idx,active_window_starts_s=np.array([0.,1.]),active_window_ends_s=np.array([1.,2.]),acquisition_metadata=[{'configured_duration_s':1.},{'configured_duration_s':1.}],t3p_files=['a.t3p','b.t3p'],calibration_sha256='synthetic',charge_window_ns=190.,maximum_span_ns=250.,localization=acc)
        originals=[a.copy() for a in cols]
        with tempfile.TemporaryDirectory() as tmp:
            rois=load_port_rois(roi_file(tmp)); r=pnr_report(data,cfg,rois=rois)
            for p,q in enumerate(r['populations']):
                valid=(data.bad_energy_pixels==0)&np.isfinite(data.energy_keV)
                mask=np.ones(len(idx),bool) if p==0 else valid&(data.toa_s>=cfg.start_s)&(data.toa_s<=cfg.end_s)&(data.energy_keV>=20)&(data.energy_keV<=30)
                self.assertEqual(q['counts_map'].sum(),mask.sum()); self.assertEqual(sum(g['valid_energy'] for g in q['groups']),(mask&valid).sum())
                high=mask&valid&(data.energy_keV>=40)
                self.assertEqual(q['high_energy_map'].sum(),high.sum()); self.assertEqual(sum(g['high_energy'] for g in q['groups']),high.sum())
                for g in range(5):
                    m=mask&valid&(np.minimum(data.cluster_size,5)==g+1)
                    np.testing.assert_array_equal(q['energy_by_size'][g],np.histogram(data.energy_keV[m],bins=r['energy_edges_keV'])[0])
                h=np.histogram2d(data.cluster_span_ns[mask&valid],data.energy_keV[mask&valid],bins=(r['span_edges_ns'],r['energy_edges_keV']))[0]
                np.testing.assert_array_equal(q['energy_by_span'],h)
                for row in q['ports']:
                    x0,x1,y0,y1=rois.sets[0 if row['layout']=='out' else 1][row['port']-1]
                    inside=mask&(data.x>=x0)&(data.x<x1)&(data.y>=y0)&(data.y<y1)
                    self.assertEqual(row['clusters'],inside.sum()); self.assertEqual(row['high_energy'],(inside&high).sum())
                expected=0.
                for a in range(2):
                    m=mask&(idx==a); counts=np.zeros((256,512)); np.add.at(counts,(data.y[m].astype(int),data.x[m].astype(int)),1)
                    dur=1. if p==0 else min(a+1,cfg.end_s)-max(a,cfg.start_s)
                    expected+=model_maps(counts,dur,190.)[0].sum()
                self.assertAlmostEqual(q['model']['expected_forward_neighbor_pairs'],expected,places=13)
            self.assertEqual(sum(g['repeated_pixel_clusters'] for g in r['populations'][0]['repeated_pixels']),2)
            self.assertEqual(sum(g['high_energy'] for g in r['populations'][0]['groups']),6)
            self.assertEqual(sum(g['high_energy'] for g in r['populations'][1]['groups']),0)
            path=Path(tmp)/'pnr.json'; save_report(path,r); self.assertEqual(json.loads(path.read_text())['phase'],4)
            r2=pnr_report(data,replace(cfg,energy_max_keV=40.),acquisitions=(1,)); self.assertIsNone(r2['populations'][1]['repeated_pixels'])
            data.acquisition_metadata[1]['configured_duration_s']=None
            r3=pnr_report(data,cfg,acquisitions=(1,)); self.assertIsNone(r3['populations'][0]['model']); self.assertEqual(r3['populations'][0]['counts_map'].sum(),8)
        for old,new in zip(originals,cols): np.testing.assert_array_equal(old,new)

    def test_validation(self):
        c=PNRConfig(0.,1.,20.,30.)
        for v in (replace(c,high_energy_keV=-1.),replace(c,energy_bin_keV=.03),replace(c,span_bin_ns=0),replace(c,end_s=0.),replace(c,coincidence_window_ns=np.nan)):
            with self.assertRaises(ValueError): v.validate()

if __name__=='__main__': unittest.main()
