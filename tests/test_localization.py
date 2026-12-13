"""Run from project root: python -m unittest discover -s tests -v."""
import unittest
import tempfile
import json
from pathlib import Path
import numpy as np
from core.charge_sharing import _cluster_calibrated, cluster_charge_sharing
from analysis.localization_diagnostics import (LocalizationAccumulator, LocalizationConfig,
    new_state, ALL, USABLE, COMPETING, REPEAT, EXTRA, TIE2, TIE3, TIE4, OVERFLOW, FRACTION)


def run_kernel(positions, energies, times=None, config=None, offset=0.):
    n=len(energies)
    t=np.asarray(times if times is not None else np.arange(n)*1e-9,dtype=np.float64)
    x,y=np.asarray(positions,dtype=np.float64).T.copy()
    en=np.asarray(energies,dtype=np.float64)
    chips=(x//256).astype(np.int32)
    valid=np.isfinite(en); geom=np.ones(n,dtype=bool); tot=np.ones(n,dtype=np.float64)
    out=tuple(np.empty(n,dtype=d) for d in (np.float64,)*5+(np.int32,np.int32,np.float64,np.int16))
    state=new_state(config) if config else None
    opt=(None,None,None,state,config.thresholds,config.margin_edges,config.parameters(offset)) if config else ()
    written,rejected=_cluster_calibrated(t,tot,x,y,en,chips,geom,valid,190e-9,250e-9,*out,*opt)
    return tuple(v[:written] for v in out),rejected,state

class LocalizationTests(unittest.TestCase):
    def test_cases_and_identity(self):
        cases=[([(10,10),(11,10)],[6.,17.]),
               ([(10,10),(11,10)],[11.5,11.5]),
               ([(10,10),(11,10),(10,11)],[8.,8.,8.]),
               ([(10,10),(11,10),(10,11),(11,11)],[6.625]*4),
               ([(10,10),(11,10),(10,10)],[12.,11.,12.]),
               ([(10,10),(11,10)],[11.5,11.500000001]),
               ([(10,10),(11,10)],[np.nan,12.]),
               ([(10,10)],[23.]),
               ([(10,10),(11,10)],[2.,70.])]
        c=LocalizationConfig(end_s=1.,energy_min_keV=20.,energy_max_keV=26.)
        pos=[]; en=[]; times=[]
        for i,(p,e) in enumerate(cases):
            pos.extend(p); en.extend(e); times.extend(i*1e-5+np.arange(len(e))*1e-9)
        baseline,br,_=run_kernel(pos,en,times)
        observed,rr,state=run_kernel(pos,en,times,config=c)
        self.assertEqual(br,rr)
        for a,b in zip(baseline,observed): np.testing.assert_array_equal(a,b)
        self.assertEqual(len(observed[0]),len(cases)); self.assertEqual(observed[0][0],11); self.assertEqual(observed[3][0],23)
        totals,near,hist,frac,maps=state
        for key,n in ((ALL,9),(USABLE,8),(COMPETING,7),(REPEAT,1),(EXTRA,1),(TIE2,1),(TIE3,1),(TIE4,1),(OVERFLOW,1)):
            self.assertEqual(totals[0,:,key].sum(),n,key)
        self.assertEqual(near[0,:,0].sum(),3); self.assertEqual(near[0,:,1].sum(),4)
        self.assertEqual(maps[0].sum(),4); self.assertEqual(totals[1,:,ALL].sum(),5)
        np.testing.assert_array_equal(hist.sum(axis=2)+totals[:,:,OVERFLOW],totals[:,:,COMPETING])
        np.testing.assert_array_equal(frac.sum(axis=2),totals[:,:,FRACTION])
        acc=LocalizationAccumulator(c); acc.merge_acquisition([state],0)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'report.json'; acc.save_report(p); self.assertEqual(json.loads(p.read_text())['populations'][0]['exact_ties'],3)

    def test_inclusive_cuts_and_offset(self):
        c=LocalizationConfig(start_s=10.,end_s=11.,energy_min_keV=23.,energy_max_keV=24.)
        _,_,s=run_kernel([(1,1),(2,1),(3,3),(4,3)],[11.5,11.5,12.,12.],times=[0.,1e-9,1.,1.+1e-9],config=c,offset=10.)
        self.assertEqual(s[0][1,:,ALL].sum(),2); self.assertEqual(s[1][1,:,0].sum(),2)

    def test_wrapper_multi_section_and_timing(self):
        from analysis.timing_diagnostics import PhotonTimingAccumulator, PhotonTimingConfig
        n=200002
        t=(np.arange(n)//2)*1e-6+(np.arange(n)%2)*1e-9
        idx=np.tile(np.array([256,512],dtype=np.uint32),n//2); tot=np.full(n,12.)
        a=np.ones(131072); b=np.zeros_like(a); c=np.zeros_like(a); tt=np.zeros_like(a)
        args=(t,tot,idx,a,b,c,tt,190e-9,250e-9)
        baseline=cluster_charge_sharing(*args,cpu_workers=2)
        loc=LocalizationAccumulator(LocalizationConfig(end_s=1.))
        timing=PhotonTimingAccumulator(PhotonTimingConfig(start_s=0.,end_s=1.,energy_min_keV=0.,energy_max_keV=60.,energy_edges_keV=(0.,60.),histogram_step_ns=1.5625,min_clusters_per_bin=2),250.)
        observed=cluster_charge_sharing(*args,cpu_workers=2,localization=loc,photon_timing=timing)
        for a,b in zip(baseline,observed): np.testing.assert_array_equal(a,b)
        self.assertEqual(loc.state[1][0,:,0].sum(),n//2); self.assertEqual(loc.state[0][1,:,ALL].sum(),len(observed[0]))
        self.assertEqual(len(loc.acquisitions),1)

    def test_config_validation(self):
        for c in (LocalizationConfig(thresholds_keV=(-1.,)),LocalizationConfig(margin_bin_keV=0.),LocalizationConfig(margin_bin_keV=.003),LocalizationConfig(end_s=0.)):
            with self.assertRaises(ValueError): c.validate()

if __name__=='__main__': unittest.main()
