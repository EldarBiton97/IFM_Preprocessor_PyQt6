"""Independent coordinate-mask reference and Agg rendering tests."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from analysis.spatial_spectra import Region, parse_pixels, union_region, spatial_spectra
from ui.spatial_spectrum_plot import draw_spatial_spectra, draw_region_map


class SpatialSpectraTests(unittest.TestCase):
    def setUp(self):
        self.data=SimpleNamespace(x=np.array([114,114,115,117,118,114,255,256,511,115,114,114],float),
            y=np.array([207,207,208,210,210,211,0,0,255,208,207,207],float),
            toa_s=np.arange(12,dtype=float),energy_keV=np.array([19,20,23,26,25,24,0,80,80,40,np.nan,23.]),
            bad_energy_pixels=np.array([0,0,0,0,0,0,0,0,0,1,1,0]),
            cluster_size=np.array([1,2,4,8,3,2,1,9,100000,4,2,7]))
        self.regions=[parse_pixels('pixels','114,207; 115,208; 114,207'),Region('P2',((114,118,207,211),)),Region('edge',((255,257,0,1),(511,512,255,256))),Region('empty',((0,1,0,1),))]
    def test_reference_and_overlap(self):
        regs=self.regions+[union_region('union',self.regions)]
        with patch('analysis.spatial_spectra.CHUNK',3):
            report=spatial_spectra(self.data,regs,1,11,0,80,1)
        d=self.data
        for r in report['results']:
            mask=np.zeros(len(d.x),bool)
            for x0,x1,y0,y1 in r['region'].bounds:
                mask|=(d.x>=x0)&(d.x<x1)&(d.y>=y0)&(d.y<y1)
            t=mask&(d.toa_s>=1)&(d.toa_s<=11)
            s=t&(d.bad_energy_pixels==0)&np.isfinite(d.energy_keV)&(d.energy_keV>=0)&(d.energy_keV<=80)
            self.assertEqual(r['time_total'],int(t.sum())); self.assertEqual(r['selected_total'],int(s.sum()))
            np.testing.assert_array_equal(r['total'],np.histogram(d.energy_keV[s],bins=report['edges'])[0])
            for k in np.unique(d.cluster_size[t]):
                h=np.histogram(d.energy_keV[s&(d.cluster_size==k)],bins=report['edges'])[0]
                np.testing.assert_array_equal(r['histograms'].get(k,np.zeros_like(h)),h)
            self.assertEqual(r['largest_time_size'],max(d.cluster_size[t],default=None))
        self.assertEqual(report['results'][0]['pixels'],2)
        self.assertEqual(report['results'][1]['pixels'],16)
        self.assertEqual(report['results'][2]['largest_selected_size'],100000)
        self.assertLess(report['results'][-1]['selected_total'],sum(r['selected_total'] for r in report['results'][:-1]))
    def test_energy_and_coordinate_edges(self):
        r=spatial_spectra(self.data,[self.regions[1]],0,11,20,26,.5)['results'][0]
        self.assertEqual(r['selected_total'],4); self.assertEqual(r['invalid'],2); self.assertEqual(r['outside_energy'],1)
        self.assertEqual(r['selected_counts'],{2:1,4:1,7:1,8:1})
        for bounds in [(-1,1,0,1),(0,513,0,1),(0,0,0,1),(0,1,0,257),(0.,1,0,1)]:
            with self.assertRaises(ValueError): Region('bad',(bounds,)).mask()
        for text in ['','1,2,3','512,0','0,-1','1.5,2']:
            with self.assertRaises(ValueError): parse_pixels('bad',text)
        with self.assertRaises(ValueError): spatial_spectra(self.data,[self.regions[0]]*2,0,11,0,80,1)
        with self.assertRaises(ValueError): spatial_spectra(self.data,self.regions,0,11,0,80,0)
        self.data.x[0]=.5
        with self.assertRaises(ValueError): spatial_spectra(self.data,self.regions,0,11,0,80,1)
    def test_plotting_and_empty(self):
        report=spatial_spectra(self.data,self.regions,0,11,0,80,1)
        fig=Figure(); canvas=FigureCanvasAgg(fig); ax=fig.add_subplot(111)
        draw_spatial_spectra(ax,report,{'P2','edge'},{4,100000},True,True,True)
        self.assertEqual(len(ax.patches),4); self.assertEqual(ax.get_yscale(),'log'); canvas.draw()
        ax.clear(); draw_region_map(ax,np.zeros((512,256)),self.regions); canvas.draw()
        self.assertEqual(ax.get_xlim(),(-.5,511.5)); self.assertEqual(ax.get_ylim(),(-.5,255.5))
        empty=spatial_spectra(self.data,self.regions,20,21,0,80,1)
        self.assertTrue(all(r['time_total']==0 and r['largest_selected_size'] is None for r in empty['results']))

if __name__=='__main__': unittest.main()
