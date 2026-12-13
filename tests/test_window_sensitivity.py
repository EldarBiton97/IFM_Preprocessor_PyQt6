"""Phase 5: actual synthetic raw-file sweep vs independent production reruns."""
import base64,json,tempfile,unittest
from dataclasses import replace
from pathlib import Path
import numpy as np
from core.reconstruction import process_dataset
from core.t3p_reader import T3P_RECORD_DTYPE
from analysis.window_sensitivity import SweepConfig,sweep_report,save_report,COLUMNS
from analysis.port_diagnostics import load_port_rois
from test_ports import roi_file

def synthetic_files(root,with_info=True,nfiles=2):
    xml=root/'calibration.xml'; a=np.ones(131072); z=np.zeros_like(a)
    xml.write_text('<root>'+''.join(f'<calib{k}>{base64.b64encode(v.tobytes()).decode()}</calib{k}>' for k,v in zip('abct',(a,z,z,z)))+'</root>')
    paths=[]
    events=[(10,10,1,17),(11,10,6,6),(20,20,40,23),(21,20,48,23),(30,30,80,40),(14,10,120,23),(10,10,121,23)]
    for i in range(nfiles):
        p=root/f'obj_out_r{i}.t3p'; rec=np.zeros(len(events),T3P_RECORD_DTYPE)
        for j,(x,y,t,e) in enumerate(events):
            rec[j]['matrixIdx']=256*x+255-y; rec[j]['toa']=t; rec[j]['tot']=e
        rec.tofile(p); paths.append(str(p))
        if with_info: Path(str(p)+'.info').write_text(f'"Start time" (\nnumber\n{100+i*.00001:.8f}\n"Acq time" (\nnumber\n0.000005\n"Threshold" (\nnumber\n5\n')
    return xml,paths

class SweepTests(unittest.TestCase):
    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); xml,paths=synthetic_files(root); rois=load_port_rois(roi_file(root))
            for mode in ('contiguous','wall_clock'):
                data=process_dataset(d,str(xml),190.,250.,cpu_workers=1,selected_files=paths,timeline_mode=mode,use_threshold_fallback=False)
                old=[getattr(data,k).copy() for k in COLUMNS]; cfg=SweepConfig(0.,float(data.active_window_ends_s[-1]),20.,26.,link_windows_ns=(100.,230.),integration_windows_ns=(50.,100.),high_energy_keV=40.,ports=(1,2),phase=.25)
                report=sweep_report(data,cfg,rois)
                self.assertEqual([q['link_window_ns'] for q in report['results']],[100.,190.,230.]); self.assertTrue(all(q['nominal_verified'] for q in report['acquisitions']))
                for q in report['results']:
                    alt=process_dataset(d,str(xml),q['link_window_ns'],250.,cpu_workers=1,selected_files=paths,timeline_mode=mode,use_threshold_fallback=False)
                    for name,p in q['populations'].items():
                        valid=(alt.bad_energy_pixels==0)&np.isfinite(alt.energy_keV); selected=valid&(alt.toa_s>=cfg.start_s)&(alt.toa_s<=cfg.end_s)&(alt.energy_keV>=20)&(alt.energy_keV<=26)
                        m=np.ones(len(valid),bool) if name=='all' else selected
                        self.assertEqual(p['clusters'],m.sum()); self.assertEqual(p['high_energy'],(m&valid&(alt.energy_keV>=40)).sum()); self.assertEqual(sum(p['sizes']),m.sum())
                        for g in range(5): np.testing.assert_array_equal(p['spectrum_by_size'][g],np.histogram(alt.energy_keV[m&valid&(np.minimum(alt.cluster_size,5)==g+1)],report['energy_edges_keV'])[0])
                        union=np.zeros(len(valid),bool)
                        for li,layout in enumerate(('out','in')):
                            for j,bounds in enumerate(rois.sets[li]):
                                if bounds is None: self.assertIsNone(p['ports'][layout][j]); continue
                                x0,x1,y0,y1=bounds; inside=(alt.x>=x0)&(alt.x<x1)&(alt.y>=y0)&(alt.y<y1)
                                self.assertEqual(p['ports'][layout][j],(m&inside).sum())
                                if li==0 and j in (0,1):union|=inside
                        self.assertEqual(p['union_count'],(m&union).sum())
                        for scope,mask in [('detector',m),('port_union',m&union)]:
                            for o in p['occupancy'][scope]:
                                dense=np.zeros(5,np.int64); w=o['window_ns']*1e-9
                                for i,(a,b) in enumerate(zip(alt.active_window_starts_s,alt.active_window_ends_s)):
                                    if name=='export':a=max(a,cfg.start_s); b=min(b,cfg.end_s)
                                    a+=cfg.phase*w; n=int(np.floor((b-a)/w)); ed=a+np.arange(n+1)*w; ts=alt.toa_s[mask&(alt.acquisition_index==i)]; ts=ts[(ts>=ed[0])&(ts<ed[-1])]; h=np.histogram(ts,ed)[0]
                                    dense+=np.array([(h==0).sum(),(h==1).sum(),(h==2).sum(),(h>=3).sum(),h.sum()])
                                np.testing.assert_array_equal(dense,[o[k] for k in ('empty','single','double','three_or_more','photons')])
                self.assertGreater(report['results'][0]['populations']['all']['clusters'],report['results'][-1]['populations']['all']['clusters'])
                for k,v in zip(COLUMNS,old):np.testing.assert_array_equal(getattr(data,k),v)
                out=root/'sweep.json'; save_report(out,report); self.assertEqual(json.loads(out.read_text())['phase'],5)
                one=sweep_report(data,cfg,None,acquisitions=(1,));self.assertEqual(len(one['acquisitions']),1); self.assertIsNone(one['results'][0]['populations']['all']['ports'])
    def test_input_guard_and_unknown_exposure(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); xml,paths=synthetic_files(root,False,1); data=process_dataset(d,str(xml),190.,250.,cpu_workers=1,selected_files=paths)
            c=SweepConfig(0.,1.,20.,26.,link_windows_ns=(190.,),integration_windows_ns=(20.,))
            r=sweep_report(data,c);self.assertIsNone(r['results'][0]['populations']['all']['occupancy']['detector'])
            for bad in (replace(c,link_windows_ns=(300.,)),replace(c,phase=1.),replace(c,integration_windows_ns=(0.,))):
                with self.assertRaises(ValueError):sweep_report(data,bad)
            a=np.fromfile(paths[0],dtype=T3P_RECORD_DTYPE);a[0]['tot']=18;a.tofile(paths[0]);
            with self.assertRaisesRegex(ValueError,'Nominal rerun mismatch'):sweep_report(data,c)
            xml.write_text(xml.read_text()+'\n')
            with self.assertRaisesRegex(ValueError,'Calibration XML changed'):sweep_report(data,c)

if __name__=='__main__':unittest.main()
