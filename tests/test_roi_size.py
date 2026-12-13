"""Phase 7: geometry, actual raw-file sweep, independent reference, guards."""
import json,tempfile,unittest
from pathlib import Path
from dataclasses import replace
import numpy as np
from analysis.roi_size_sensitivity import ROISizeConfig,resize_layout,roi_size_report,save_report
from analysis.port_diagnostics import load_port_rois,PortROIs
from core.reconstruction import process_dataset
from core.t3p_reader import T3P_RECORD_DTYPE
from analysis.window_sensitivity import COLUMNS
from test_ports import roi_file
from test_window_sensitivity import synthetic_files

class ROISizeTests(unittest.TestCase):
    def test_geometry_and_guards(self):
        with tempfile.TemporaryDirectory() as d:
            r=load_port_rois(roi_file(d)); cfg=ROISizeConfig(0.,1.,20.,26.,ports=(1,2,6))
            sizes,_,_,_,derived=cfg.validate(r); self.assertEqual(sizes,(2,4,6))
            for s in sizes:
                for orig,b in zip(r.out,derived[s].out):
                    if orig is None:self.assertIsNone(b);continue
                    self.assertEqual((b[1]-b[0],b[3]-b[2]),(s,s));self.assertEqual((b[0]+b[1],b[2]+b[3]),(orig[0]+orig[1],orig[2]+orig[3]))
            self.assertEqual(derived[4].out,r.out);self.assertEqual(resize_layout(r,1,4).out,r.inside)
            for c in (replace(cfg,sizes=(3,)),replace(cfg,sizes=(20,)),replace(cfg,ports=(3,)),replace(cfg,phase=1.)):
                with self.assertRaises(ValueError):c.validate(r)
            for regions in [((0,4,10,14),)+(None,)*5,((252,256,10,14),)+(None,)*5,((10,14,10,14),(14,18,10,14))+(None,)*4]:
                rr=PortROIs('test','x',True,regions,regions)
                with self.assertRaises(ValueError):resize_layout(rr,0,6)
    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); xml,paths=synthetic_files(root); r=load_port_rois(roi_file(root))
            # Equal-energy doublet at the nominal right boundary, away from earlier hits.
            for path in paths:
                rec=np.fromfile(path,dtype=T3P_RECORD_DTYPE); extra=np.zeros(2,dtype=T3P_RECORD_DTYPE)
                extra['matrixIdx']=[13*256+244,14*256+244];extra['toa']=[150,151];extra['tot']=12
                np.concatenate((rec,extra)).tofile(path)
            for mode in ('contiguous','wall_clock'):
                data=process_dataset(d,str(xml),190.,250.,cpu_workers=1,selected_files=paths,timeline_mode=mode,use_threshold_fallback=False)
                baseline=[getattr(data,k).copy() for k in COLUMNS]
                cfg=ROISizeConfig(0.,float(data.active_window_ends_s[-1]),20.,26.,ports=(1,2),integration_windows_ns=(50.,100.),phase=.25)
                report=roi_size_report(data,cfg,r)
                self.assertEqual([q['size'] for q in report['results']],[2,4,6]); self.assertTrue(all(q['nominal_verified'] for a in report['acquisitions'] for q in a['results']))
                for q in report['results']:
                    masks=[]
                    for b in q['bounds']:
                        if b is None:masks.append(None);continue
                        a,c,lo,hi=b;masks.append((data.x>=a)&(data.x<c)&(data.y>=lo)&(data.y<hi))
                    masks.append(masks[0]|masks[1]); valid=(data.bad_energy_pixels==0)&np.isfinite(data.energy_keV)
                    sel=valid&(data.toa_s>=cfg.start_s)&(data.toa_s<=cfg.end_s)&(data.energy_keV>=20)&(data.energy_keV<=26)
                    for name,p in q['populations'].items():
                        for mask,(label,scope) in zip(masks,p['scopes'].items()):
                            if mask is None:self.assertIsNone(scope);continue
                            m=mask if name=='all' else mask&sel
                            self.assertEqual(scope['count'],m.sum());np.testing.assert_array_equal(scope['spectrum'],np.histogram(data.energy_keV[m&valid],report['energy_edges_keV'])[0]);self.assertEqual(scope['valid_energy'],(m&valid).sum())
                            rate_count=0
                            for i,(a,b) in enumerate(zip(data.active_window_starts_s,data.active_window_ends_s)):
                                if name=='export':a=max(a,cfg.start_s);b=min(b,cfg.end_s)
                                rate_count+=np.count_nonzero(m&(data.acquisition_index==i)&(data.toa_s>=a)&(data.toa_s<b))
                            self.assertEqual(scope['exposure_count'],rate_count);self.assertAlmostEqual(scope['rate_hz'],rate_count/p['exposure_s'])
                            for o in scope['occupancy']:
                                dense=np.zeros(5,np.int64);w=o['window_ns']*1e-9
                                for i,(a,b) in enumerate(zip(data.active_window_starts_s,data.active_window_ends_s)):
                                    if name=='export':a=max(a,cfg.start_s);b=min(b,cfg.end_s)
                                    a+=cfg.phase*w;n=int(np.floor((b-a)/w));ed=a+np.arange(n+1)*w;ts=data.toa_s[m&(data.acquisition_index==i)];ts=ts[(ts>=ed[0])&(ts<ed[-1])];h=np.histogram(ts,ed)[0];dense+=np.array([(h==0).sum(),(h==1).sum(),(h==2).sum(),(h>=3).sum(),h.sum()])
                                np.testing.assert_array_equal(dense,[o[k] for k in ('empty','single','double','three_or_more','photons')])
                            if label!='union':
                                for amb in scope['boundary_ambiguity']:self.assertLessEqual(amb['min_count'],scope['count']);self.assertGreaterEqual(amb['max_count'],scope['count'])
                    p1=q['populations']['export']['scopes']['P1']['boundary_ambiguity'][0];self.assertEqual(p1['exact_boundary_ties'],len(paths) if q['size']==4 else 0)
                for k,b in zip(COLUMNS,baseline):np.testing.assert_array_equal(getattr(data,k),b)
                out=root/'report.json';save_report(out,report);self.assertEqual(json.loads(out.read_text())['phase'],7)
    def test_unknown_exposure_and_changed_inputs(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);xml,paths=synthetic_files(root,False,1);r=load_port_rois(roi_file(root));data=process_dataset(d,str(xml),190.,250.,cpu_workers=1,selected_files=paths)
            cfg=ROISizeConfig(0.,1.,20.,26.,sizes=(4,),ports=(1,2))
            report=roi_size_report(data,cfg,r);p=report['results'][0]['populations']['export']['scopes']['P1'];self.assertIsNone(p['rate_hz']);self.assertIsNone(p['occupancy'])
            a=np.fromfile(paths[0],dtype=T3P_RECORD_DTYPE);a[0]['tot']=18;a.tofile(paths[0])
            with self.assertRaisesRegex(ValueError,'Nominal rerun mismatch'):roi_size_report(data,cfg,r)
            xml.write_text(xml.read_text()+'\n')
            with self.assertRaisesRegex(ValueError,'Calibration XML changed'):roi_size_report(data,cfg,r)

if __name__=='__main__':unittest.main()
