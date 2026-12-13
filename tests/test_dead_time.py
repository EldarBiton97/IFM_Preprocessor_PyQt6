"""Phase 6 synthetic and end-to-end tests."""
import json,tempfile,unittest
from pathlib import Path
import numpy as np
from analysis.dead_time_diagnostics import DeadTimeConfig,capture,dead_time_report,save_report,detector_map,_state,_add,_pack
from core.reconstruction import process_dataset
from test_window_sensitivity import synthetic_files,COLUMNS
from test_ports import roi_file
from analysis.port_diagnostics import load_port_rois

class DeadTimeTests(unittest.TestCase):
    def test_interval_union_reference(self):
        rng=np.random.default_rng(123); t=np.sort(rng.integers(0,10000,1000))*1e-9; tot=rng.integers(0,1024,len(t),dtype=np.uint16); idx=rng.choice(np.array([0,255,65536,131071],np.uint32),len(t)); lo,hi=2e-6,8e-6
        c,b,h,o=capture(t,tot,idx,lo,hi,475.,25.,25.,400,3.125)
        for p in np.unique(idx):
            ts=t[idx==p]; d=(475+25*tot[idx==p].astype(float))*1e-9; mask=(ts>=lo)&(ts<hi); intervals=sorted((max(a,lo),min(a+v,hi)) for a,v in zip(ts,d) if min(a+v,hi)>max(a,lo)); total=0.; end=-np.inf
            for a,z in intervals:
                total+=max(0,z-max(a,end));end=max(end,z)
            self.assertAlmostEqual(b[p],total,places=15); self.assertEqual(c[0,p],mask.sum()); self.assertEqual(c[1,p],mask[1:].sum()); self.assertEqual(c[2,p],((np.diff(ts)*1e9+3.125<d[:-1]*1e9)&mask[1:]).sum()); self.assertEqual(c[4,p],((tot[idx==p]==1023)&mask).sum())
        self.assertEqual(h.sum()+o,c[1].sum()); self.assertLessEqual(b.max(),hi-lo+1e-15)
        s=_state(400);_add(s,c,b,h,o,hi-lo);q=_pack(s,None,False);self.assertEqual(q['hits'],c[0].sum());self.assertLess(q['model_eligible_hits'],q['hits']);self.assertAlmostEqual(q['mean_busy_fraction'],b.sum()/((hi-lo)*131072))
        m=detector_map(np.arange(131072));self.assertEqual(m[255,0],0);self.assertEqual(m[0,511],65536);self.assertEqual(m[255,256],131071)
    def test_known_busy_and_loss(self):
        t=np.array([0,100,1000,2000])*1e-9;tot=np.array([1,1,1,1],np.uint16);idx=np.array([0,0,1,1],np.uint32)
        c,b,h,o=capture(t,tot,idx,50e-9,2500e-9,475.,25.,25.,400,0.)
        self.assertAlmostEqual(b[0],550e-9);self.assertAlmostEqual(b[1],1000e-9);self.assertEqual(c[3,0],1);self.assertEqual(c[3,1],0)
        s=_state(400);_add(s,c,b,h,o,2450e-9);self.assertEqual(s['model_hits'][0],0); self.assertAlmostEqual(s['lost'][1],2*1000/1450)
    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);xml,paths=synthetic_files(root);rois=load_port_rois(roi_file(root));data=process_dataset(d,str(xml),190.,250.,cpu_workers=1,selected_files=paths)
            old=[getattr(data,k).copy() for k in COLUMNS]; cfg=DeadTimeConfig(0.,float(data.active_window_ends_s[-1]));r=dead_time_report(data,cfg,rois);p=r['populations']['full'];self.assertEqual(p['hits'],14);self.assertEqual(p['same_pixel_gaps'],2);self.assertAlmostEqual(p['exposure_s'],1e-5); self.assertEqual(sum(map(sum,p['maps']['hits'])),14);self.assertEqual(r['populations']['time_cut']['hits'],14)
            for k,v in zip(COLUMNS,old):np.testing.assert_array_equal(getattr(data,k),v)
            f=root/'dead.json';save_report(f,r);self.assertEqual(json.loads(f.read_text())['phase'],6)
            with open(paths[0],'ab') as f:f.write(b'\0')
            with self.assertRaisesRegex(ValueError,'file size changed'):dead_time_report(data,cfg)
    def test_unknown_exposure(self):
        with tempfile.TemporaryDirectory() as d:
            xml,paths=synthetic_files(Path(d),False,1);data=process_dataset(d,str(xml),190.,250.,cpu_workers=1,selected_files=paths);p=dead_time_report(data,DeadTimeConfig(0.,1.))['populations']['full'];self.assertEqual(p['hits'],7);self.assertIsNone(p['raw_hit_rate_hz']);self.assertIsNone(p['estimated_lost_pixel_hits']);self.assertIsNone(p['maps']['busy_fraction'])
if __name__=='__main__':unittest.main()
