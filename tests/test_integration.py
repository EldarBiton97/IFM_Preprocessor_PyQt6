"""Phase 8: complete diagnostic snapshot, HDF5 invariance and optional baseline.

Set IFM_BASELINE to the extracted root-audit project and IFM_DOWNSTREAM to the
original downstream .py file to additionally exercise independent consumers.
"""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import h5py
import numpy as np
from test_window_sensitivity import synthetic_files, COLUMNS
from test_ports import roi_file
from core.reconstruction import process_dataset
from analysis.localization_diagnostics import LocalizationConfig
from analysis.timing_diagnostics import PhotonTimingConfig
from analysis.port_diagnostics import load_port_rois
from analysis.port_occupancy import sensitivity_report, occupancy_counts
from analysis.pnr_diagnostics import PNRConfig, pnr_report
from analysis.window_sensitivity import SweepConfig, sweep_report
from analysis.dead_time_diagnostics import DeadTimeConfig, dead_time_report
from analysis.roi_size_sensitivity import ROISizeConfig, roi_size_report
from data_export.hdf5_export import export_processed_hdf5
from data_export.diagnostics_export import build_report, save_report


def compare_hdf5(test, first, second):
    with h5py.File(first,'r') as a, h5py.File(second,'r') as b:
        names=[]; other=[]; a.visit(names.append); b.visit(other.append)
        test.assertEqual(names,other)
        for name in ['/',*names]:
            x,y=a[name],b[name]; test.assertEqual(type(x),type(y))
            test.assertEqual(set(x.attrs),set(y.attrs))
            for k in x.attrs:
                if k!='created_utc': np.testing.assert_array_equal(x.attrs[k],y.attrs[k],err_msg=f'{name}:{k}')
            if isinstance(x,h5py.Dataset):
                test.assertEqual((x.dtype,x.shape,x.compression,x.chunks,x.shuffle),(y.dtype,y.shape,y.compression,y.chunks,y.shuffle))
                np.testing.assert_array_equal(x[...],y[...],err_msg=name)


class IntegrationTests(unittest.TestCase):
    def test_unknown_exposure_occupancy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); xml,paths=synthetic_files(root,False,1); rois=load_port_rois(roi_file(root,True))
            cuts=dict(start_s=0.,end_s=1.,energy_min_keV=20.,energy_max_keV=26.)
            data=process_dataset(tmp,str(xml),190.,250.,cpu_workers=1,selected_files=paths,
                localization_config=LocalizationConfig(**cuts,port_rois=rois,capture_port_occupancy=True))
            r=sensitivity_report(data,0,(1,2),.5,(20.,))
            self.assertGreater(r['photon_counts']['nominal'],0)
            self.assertEqual(r['occupancy_acquisitions'],[])
            self.assertEqual(r['acquisitions'][0]['occupancy_omitted_reason'],'Unknown configured exposure')
            self.assertEqual(r['windows'][0]['nominal']['windows'],0)
            self.assertIsNone(r['windows'][0]['nominal']['p1_given_nonempty'])

    def test_full_snapshot_and_export_invariance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); xml,paths=synthetic_files(root); roi_path=roi_file(root,True)
            raw=json.loads(roi_path.read_text()); raw['rois']['out'][2:5]=[[40,44,40,44],[50,54,50,54],[60,64,60,64]]; raw['rois']['in']=raw['rois']['out']; roi_path.write_text(json.dumps(raw))
            rois=load_port_rois(roi_path)
            for mode in ('contiguous','wall_clock'):
                args=(tmp,str(xml),190.,250.); kw=dict(cpu_workers=1,selected_files=paths,timeline_mode=mode,use_threshold_fallback=False)
                plain=process_dataset(*args,**kw)
                cuts=dict(start_s=0.,end_s=float(plain.active_window_ends_s[-1]),energy_min_keV=20.,energy_max_keV=26.)
                timing=PhotonTimingConfig(**cuts,energy_edges_keV=(0.,10.,20.,60.),min_clusters_per_bin=2)
                loc=LocalizationConfig(**cuts,port_rois=rois,capture_port_occupancy=True)
                data=process_dataset(*args,**kw,photon_timing_config=timing,localization_config=loc)
                for k in (*COLUMNS,'acquisition_index','neighbor_dt_counts','neighbor_dt_fine_counts'):
                    np.testing.assert_array_equal(getattr(plain,k),getattr(data,k))
                base=str(root/'plain.h5'); observed=str(root/'observed.h5')
                export_args=('synthetic',0.,cuts['end_s'],1e-6,20.,26.)
                export_processed_hdf5(base,plain,*export_args)
                ex=export_processed_hdf5(observed,data,*export_args)
                compare_hdf5(self,base,observed)
                completed=dict(port_occupancy=sensitivity_report(data,0,(1,2),.5,(20.,100.)),
                    merging=pnr_report(data,PNRConfig(**cuts),rois=rois),
                    charge_window=sweep_report(data,SweepConfig(**cuts,link_windows_ns=(100.,230.),integration_windows_ns=(20.,100.),ports=(1,2)),rois),
                    dead_time=dead_time_report(data,DeadTimeConfig(cuts['start_s'],cuts['end_s']),rois),
                    roi_size=roi_size_report(data,ROISizeConfig(**cuts,ports=(1,2),integration_windows_ns=(20.,100.)),rois))
                r=build_report(data,cuts,rois=rois,completed=completed)
                self.assertTrue(all(v['status']=='available' for v in r['diagnostics'].values()),[(k,v['status']) for k,v in r['diagnostics'].items()]);self.assertEqual(r['selection_counts']['selected_for_export'],ex['exported_photons'])
                self.assertEqual(data.localization.report()['populations'][1]['total_clusters'],ex['exported_photons'])
                out=root/'qa.json';save_report(out,r); restored=json.loads(out.read_text());self.assertEqual(restored['schema_version'],1); self.assertEqual(len(restored['diagnostics']),8)
                old=out.read_bytes()
                with self.assertRaises(ValueError):save_report(out,{'bad':float('nan')})
                self.assertEqual(out.read_bytes(),old)
                r2=build_report(data,dict(cuts,energy_min_keV=21.),rois=None,completed={'port_occupancy':completed['port_occupancy']})
                self.assertEqual(r2['diagnostics']['localization']['status'],'different_selection');self.assertEqual(r2['diagnostics']['port_boundary']['status'],'different_selection');self.assertEqual(r2['diagnostics']['port_occupancy']['status'],'different_selection');self.assertEqual(r2['diagnostics']['merging']['status'],'not_computed')
                missing=build_report(plain,cuts);self.assertTrue(all(v['status']=='not_computed' for v in missing['diagnostics'].values()))
                compare_hdf5(self,base,observed)
                if os.environ.get('IFM_BASELINE'):
                    baseline=str(root/'baseline.h5'); code='from core.reconstruction import process_dataset; from data_export.hdf5_export import export_processed_hdf5; import json,sys; args,kw,out,exp=json.loads(sys.argv[1]); data=process_dataset(*args,**kw); export_processed_hdf5(out,data,*exp)'
                    subprocess.run([sys.executable,'-c',code,json.dumps([args,kw,baseline,export_args])],cwd=os.environ['IFM_BASELINE'],check=True)
                    compare_hdf5(self,baseline,observed)
                if os.environ.get('IFM_DOWNSTREAM'):
                    spec=importlib.util.spec_from_file_location('ifm_downstream_test',os.environ['IFM_DOWNSTREAM']); mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
                    meta=mod.read_metadata(observed); selected=mod.AnalysisEngine().selection(meta,mod.Cuts(0.,cuts['end_s'],20.,26.),rois.out)
                    np.testing.assert_array_equal(selected.counts,[data.localization.ports.rows(1,0,0)[p]['nominal_inside'] for p in range(6)])
                    # Same single interval, binary-exact bin width and phase.
                    w=2**-24; ts=np.array([w/4,w*1.25,w*1.5,w*3.5]); occ=occupancy_counts(ts,0.,4*w,w*1e9)
                    d=mod.sparse_window_histogram(ts,4*w,w); h=d['counts']; np.testing.assert_array_equal(occ,[h[0],h[1],h[2],sum(h[3:]),d['photons']])

if __name__=='__main__':unittest.main()
