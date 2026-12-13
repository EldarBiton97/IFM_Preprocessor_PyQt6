"""Exact-size QC spectra: independent references, plotting, and unchanged QC."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

from analysis.cluster_size_spectra import exact_cluster_spectra
from analysis.histograms import compute_qc
from analysis.timing_diagnostics import NEIGHBOR_DT_BINS, NEIGHBOR_DT_FINE_BINS, NEIGHBOR_DT_MAX_NS
from ui.energy_spectrum import draw_exact_energy


class ExactSizeTests(unittest.TestCase):
    def setUp(self):
        self.data = SimpleNamespace(
            cluster_size=np.array([1,2,3,4,7,7,12,1,2,99,100000], dtype=np.int32),
            energy_keV=np.array([20.,21.,22.,23.,24.,26.,np.nan,25.,26.,22.,50.]),
            bad_energy_pixels=np.array([0,0,0,0,0,0,1,0,1,0,0]),
            toa_s=np.arange(11, dtype=float), x=np.zeros(11), y=np.zeros(11),
            neighbor_dt_counts=np.zeros(NEIGHBOR_DT_BINS,dtype=np.int64),
            neighbor_dt_fine_counts=np.zeros(NEIGHBOR_DT_FINE_BINS,dtype=np.int64),
            neighbor_dt_edges_ns=np.linspace(0,NEIGHBOR_DT_MAX_NS,NEIGHBOR_DT_BINS+1))

    def qc(self, start=0, end=8, low=20, high=26, width=.5):
        return compute_qc(self.data,start,end,1.,low,high,energy_bin_width_keV=width)

    def test_all_sizes_and_counts(self):
        qc=self.qc()
        with patch('analysis.cluster_size_spectra._CHUNK',3):
            exact=exact_cluster_spectra(self.data,qc)
        rows={r['size']:r for r in exact['rows']}
        self.assertEqual(list(rows),[1,2,3,4,7,12,99,100000])
        self.assertEqual((exact['largest_dataset_size'],exact['largest_time_size'],exact['largest_selected_size']),(100000,12,7))
        self.assertEqual(rows[7]['selected_count'],2)
        self.assertEqual(rows[12]['selected_count'],0)
        self.assertEqual(rows[99]['time_count'],0)
        self.assertEqual(rows[100000]['dataset_count'],1)
        self.assertEqual(rows[2]['selected_count'],1)
        self.assertEqual(sum(r['dataset_count'] for r in rows.values()),11)
        self.assertEqual(sum(r['time_count'] for r in rows.values()),9)
        self.assertEqual(sum(r['selected_count'] for r in rows.values()),7)
        self.assertAlmostEqual(sum(r['selected_fraction'] for r in rows.values()),1.)
        for k,r in rows.items():
            times=self.data.toa_s; energies=self.data.energy_keV
            selected=(times>=0)&(times<=8)&(self.data.cluster_size==k)&(self.data.bad_energy_pixels==0)&(energies>=20)&(energies<=26)
            hist=np.histogram(energies[selected],bins=qc['energy_edges_keV'])[0]
            np.testing.assert_array_equal(exact['histograms'].get(k,np.zeros_like(hist)),hist)
        np.testing.assert_array_equal(sum(exact['histograms'].values()),qc['energy_counts'])
        np.testing.assert_array_equal(sum(h for k,h in exact['histograms'].items() if k>=3),qc['energy_counts_multiplet'])

    def test_empty_and_refresh(self):
        initial=exact_cluster_spectra(self.data,self.qc())
        for start,end,low,high in [(20,21,20,26),(0,8,30,40)]:
            qc=self.qc(start,end,low,high)
            exact=exact_cluster_spectra(self.data,qc,initial['dataset_counts'])
            self.assertEqual(len(exact['rows']),len(initial['rows']))
            self.assertIsNone(exact['largest_selected_size'])
            self.assertTrue(all(r['selected_fraction'] is None for r in exact['rows']))
            self.assertEqual(exact['histograms'],{})
        changed=self.qc(9,10,20,60,.1)
        exact=exact_cluster_spectra(self.data,changed,initial['dataset_counts'])
        self.assertEqual(exact['largest_selected_size'],100000)
        self.assertEqual(exact['histograms'][100000].sum(),1)

    def test_render_individual_curves(self):
        qc=self.qc(); qc['exact_cluster_spectra']=exact_cluster_spectra(self.data,qc)
        context={'energy_min_keV':20.,'energy_max_keV':26.}
        figure=Figure(); canvas=FigureCanvasAgg(figure); axis=figure.add_subplot(111)
        draw_exact_energy(axis,qc,context,{'total','size:4','size:7','size:99'},True)
        self.assertEqual(axis.get_yscale(),'log')
        self.assertEqual(len(axis.lines),4)
        np.testing.assert_array_equal(axis.lines[1].get_ydata(),qc['exact_cluster_spectra']['histograms'][4])
        np.testing.assert_array_equal(axis.lines[-1].get_ydata(),0)
        canvas.draw()
        axis.clear(); draw_exact_energy(axis,qc,context,set()); self.assertEqual(len(axis.lines),0); canvas.draw()

if __name__=='__main__': unittest.main()
