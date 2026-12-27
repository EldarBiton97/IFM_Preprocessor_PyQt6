"""Physical hit population regression using real binary records and a known calibration."""

import base64
import os
import tempfile
import time
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from matplotlib.colors import LogNorm
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QComboBox, QMessageBox

from analysis.dead_time_diagnostics import DeadTimeConfig, dead_time_report
from analysis.histograms import compute_qc
from analysis.pixel_recovery import pixel_report
from analysis.raw_image import matching_image, raw_detector_image
from analysis.spot_stability import SpotConfig, compare_spots, comparison_input
from analysis.window_sensitivity import COLUMNS
from core.reconstruction import process_dataset
from core.t3p_reader import T3P_RECORD_DTYPE, load_advacam_t3p
from data_export.hdf5_export import export_processed_hdf5
from test_integration import compare_hdf5
from test_loading import layout
from test_window_sensitivity import synthetic_files
from ui.main_window import MainWindow
from ui.plots import IMAGE_SCALE_LINEAR, IMAGE_SCALE_LOG, IMAGE_SCALE_LOG1P


def raw_fixture(root):
    xml, paths = synthetic_files(root)
    tree = ET.parse(xml)
    a = tree.find("caliba")
    calibration = np.frombuffer(base64.b64decode(a.text), dtype=np.float64).copy()
    calibration[13 * 256 + 255 - 13] = 0  # a legal hit whose energy inversion will fail
    a.text = base64.b64encode(calibration.tobytes()).decode()
    tree.write(xml)
    events = [
        (10, 10, 4, 2),
        (11, 10, 5, 17),
        (10, 11, 6, 2),
        (11, 11, 7, 2),  # one 23 keV photon at (11,10)
        (10, 10, 35, 42),  # above energy cut
        (10, 10, 64, 3),
        (11, 10, 65, 20),  # second photon at (11,10)
        (13, 13, 84, 4),  # failed calibration
        (10, 10, 110, 45),
        (10, 10, 150, 0),  # includes zero ToT
        (407, 200, 190, 25),  # opposite chip
    ]
    for file_index, path in enumerate(paths):
        rec = np.zeros(len(events), T3P_RECORD_DTYPE)
        for r, (x, y, t, tot) in zip(rec, events):
            if file_index and x in (10, 11):
                x = 21 - x
            r["matrixIdx"] = 256 * x + 255 - y if x < 256 else 65536 + 256 * (511 - x) + y
            r["overflow"], r["toa"], r["tot"] = x // 256, t, tot
        rec.tofile(path)
    return xml, paths


class RawImageTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.xml, self.paths = raw_fixture(self.root)

    def data(self, mode="contiguous"):
        return process_dataset(
            str(self.root),
            str(self.xml),
            185.0,
            250.0,
            cpu_workers=1,
            selected_files=self.paths,
            timeline_mode=mode,
        )

    def test_physical_winner_differs_from_representative(self):
        data = self.data()
        cfg = DeadTimeConfig(0.0, 1e-5)

        def report(i, lower=13.0, upper=32.0):
            return dead_time_report(
                data, cfg, layout(), (i,), spots=SpotConfig(lower, upper, segment_s=2.5e-6)
            )

        first = report(0)
        region = first["spots"]["regions"]["P1"]
        pixels = region["pixels"]
        winner = pixels[region["hottest_index"]]
        rep = max(pixels, key=lambda p: p["photons"])
        self.assertEqual((winner["x"], winner["y"], winner["hits"]), (10, 10, 5))
        self.assertEqual((rep["x"], rep["y"], rep["photons"]), (11, 10, 2))
        self.assertEqual(region["hits"], 10)
        self.assertAlmostEqual(region["maximum_hz"], 1e6)
        self.assertEqual(winner["hottest_segments"], 2)
        self.assertEqual(rep["hottest_segments"], 0)
        self.assertEqual([tuple(s["hottest_xy"]) for s in region["segments"]], [(10, 10)] * 2)
        np.testing.assert_allclose([s["hottest_hz"] for s in region["segments"]], [1.2e6, 8e5])
        np.testing.assert_allclose(region["segments"][0]["centroid_xy"], [10.75, 10.625])
        self.assertEqual(pixels[-1]["hits"], 1)
        self.assertEqual(pixels[-1]["photons"], 0)
        self.assertTrue(np.any((data.x == 13) & (data.bad_energy_pixels > 0)))
        alternate = report(0, 40.0, 50.0)["spots"]["regions"]["P1"]
        self.assertEqual(alternate["pixels"][0]["photons"], 2)
        self.assertEqual(alternate["hottest_index"], region["hottest_index"])
        for a, b in zip(alternate["segments"], region["segments"]):
            np.testing.assert_array_equal(a["pixel_hits"], b["pixel_hits"])
        pixel = pixel_report(data, cfg, 10, 10, acquisitions=(0,))
        self.assertEqual(pixel["hits"], 5)
        self.assertEqual(pixel["gap_stats"]["gaps"], 4)
        self.assertEqual(pixel["pulse_counts"][0], 1)
        self.assertAlmostEqual(pixel["busy_fraction"], 3650 / 5000)
        self.assertAlmostEqual(winner["busy_fraction"], pixel["busy_fraction"])
        comparison = compare_spots(comparison_input(first, "A"), comparison_input(report(1), "B"), "P1")
        self.assertFalse(comparison["same_pixel"])
        self.assertEqual(
            [[p["hits"] for p in m["pixels"]] for m in comparison["measurements"]], [[5, 2], [2, 5]]
        )

    def test_four_hits_one_photon_and_time_gate(self):
        data = self.data()
        r = raw_detector_image(data, 0.0, 200e-9)
        self.assertEqual(r.counts.sum(), 4)
        np.testing.assert_array_equal(r.counts[10:12, 10:12], np.ones((2, 2)))
        qc = compute_qc(data, 0.0, 200e-9, 1e-6, 13.0, 32.0)
        self.assertEqual(qc["hit_map"].sum(), 1)
        self.assertEqual(qc["hit_map"][11, 10], 1)
        self.assertEqual(data.cluster_size[0], 4)
        # The raw gate includes its left edge and excludes its right edge.
        gate = raw_detector_image(data, 100e-9, 150e-9)
        self.assertEqual(gate.counts.sum(), 2)
        self.assertEqual(gate.counts[10, 10], 1)
        self.assertEqual(gate.counts[10, 11], 1)

    def test_file_selection_alignment_exposure_and_cache(self):
        for mode, end in (("contiguous", 10e-6), ("wall_clock", 15e-6)):
            data = self.data(mode)
            with patch("analysis.raw_image.CHUNK", 2):
                r = raw_detector_image(data, 0.0, end)
            self.assertEqual(r.counts.sum(), 22)
            self.assertEqual(r.counts[200, 407], 2)
            self.assertEqual(r.counts[13, 13], 2)
            self.assertAlmostEqual(r.exposure_s, 10e-6, places=15)
            self.assertAlmostEqual(r.rate_hz[200, 407], 200000.0)
            only = raw_detector_image(data, 0.0, end, (1,))
            self.assertEqual(only.counts[10, 11], 5)
            self.assertAlmostEqual(only.rate_hz[10, 11], 1e6)
            report = dead_time_report(data, DeadTimeConfig(0.0, end), acquisitions=(1,))
            cached = matching_image(data, 0.0, end, (1,), report)
            maps = report["populations"]["time_cut"]["maps"]
            np.testing.assert_array_equal(only.counts, maps["hits"])
            np.testing.assert_array_equal(only.rate_hz, maps["rate_hz"])
            np.testing.assert_array_equal(cached.counts, only.counts)
            self.assertIsNone(matching_image(data, 0.0, end, (0,), report))
            self.assertIsNone(matching_image(data, 0.0, end, None, report))
            self.assertIsNone(matching_image(data, 1e-6, end, (1,), report))
        partial = raw_detector_image(data, 4e-6, 11e-6)
        self.assertAlmostEqual(partial.exposure_s, 2e-6, places=15)
        self.assertEqual(partial.counts.sum(), 6)
        self.assertAlmostEqual(partial.rate_hz.sum(), 3e6)
        gap = raw_detector_image(data, 6e-6, 9e-6)
        self.assertEqual(gap.counts.sum(), 0)
        self.assertIsNone(gap.rate_hz)

    def test_unknown_and_unverified_exposure_and_bad_record(self):
        self.paths = self.paths[:1]
        path = self.paths[0]
        Path(path + ".info").unlink()
        r = raw_detector_image(self.data(), 0.0, 5e-6)
        self.assertEqual(r.counts.sum(), 11)
        self.assertIsNone(r.rate_hz)
        Path(path + ".info").write_text('"Acq time" (\nnumber\n3\n')
        data = self.data()
        warned = raw_detector_image(data, 0.0, 3.0)
        self.assertIsNone(warned.rate_hz)
        self.assertEqual(warned.counts.sum(), 11)
        self.assertIn("unverified", warned.rate_unavailable)
        rec = np.fromfile(path, dtype=T3P_RECORD_DTYPE)
        rec["matrixIdx"][0] = 131072
        rec.tofile(path)
        with self.assertRaisesRegex(ValueError, "Unexpected pixel index"):
            load_advacam_t3p(path)


class RawImagePanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        xml, paths = raw_fixture(self.root)
        self.data = process_dataset(tmp.name, str(xml), 185.0, 250.0, cpu_workers=1, selected_files=paths)
        self.w = MainWindow(calibration_path=str(xml))
        self.addCleanup(self.w.close)
        self.w._on_reconstructed(self.data)
        self.w._put_field("energy_min_keV", "13")
        self.w._put_field("energy_max_keV", "32")
        self.w._render_preview()
        self.panel = self.w.detector_image
        self.w.plot_tabs.setCurrentWidget(self.panel)
        message_box = patch.object(QMessageBox, "critical")
        self.critical = message_box.start()
        self.addCleanup(message_box.stop)

    def wait(self):
        deadline = time.monotonic() + 30
        while self.w._running_thread is not None and time.monotonic() < deadline:
            QTest.qWait(10)
        self.assertIsNone(self.w._running_thread)
        self.critical.assert_not_called()

    def test_raw_peak_button_and_matching_cache(self):
        panel = self.panel
        panel.population.setCurrentIndex(1)
        panel.acq.setCurrentIndex(1)
        self.assertIsNone(panel.result)
        dead = self.w.dead_time_panel
        dead.set_pending_rois(layout())
        dead.acq.setCurrentIndex(1)
        dead.layout_choice.setCurrentIndex(1)
        dead.run.click()
        self.wait()
        dead.spot.peak.click()
        self.assertEqual([dead.coords[k].text() for k in ("x", "y")], ["10", "10"])
        self.assertEqual(panel.result.counts[10, 10], 5)
        self.assertIn("Dead Time", panel.status.text())
        panel.acq.setCurrentIndex(0)
        self.assertIsNone(panel.result)
        panel.acq.setCurrentIndex(2)
        self.assertIsNone(panel.result)
        panel.run.click()
        panel.cancel.click()
        self.wait()
        self.assertIsNone(panel.result)

    def test_plot_switches_energy_refresh_and_hdf5(self):
        data, panel = self.data, self.panel
        before = {k: getattr(data, k).copy() for k in (*COLUMNS, "acquisition_index")}
        first, second = [str(self.root / n) for n in ("before.h5", "after.h5")]
        args = ("test", 0.0, 1e-5, 1e-6, 13.0, 32.0)
        export_processed_hdf5(first, data, *args)
        qc = self.w.qc
        saved = qc["hit_map"].copy()
        panel.set_rois(layout())
        panel.overlay.setCurrentIndex(1)
        panel.population.setCurrentIndex(1)
        panel.run.click()
        self.wait()
        self.assertIs(self.w.qc, qc)
        np.testing.assert_array_equal(qc["hit_map"], saved)
        raw = panel.result
        axis = panel.data_axes[0]
        self.assertEqual(len(axis.patches), 6)
        self.assertEqual(axis.patches[0].get_xy(), (10, 10))
        self.assertEqual(axis.images[0].get_array()[200, 407], 2)
        self.assertNotIn("keV", axis.get_title())
        panel.quantity.setCurrentIndex(1)
        self.assertIn("hits/s", panel.colorbars()[0].ax.get_ylabel())
        panel.settings_button.click()
        scale = next(
            c
            for c in panel.editor.findChildren(QComboBox)
            if c.findText(IMAGE_SCALE_LOG) >= 0 and c.currentText() == IMAGE_SCALE_LINEAR
        )
        self.assertEqual(
            [scale.itemText(i) for i in range(scale.count())], [IMAGE_SCALE_LINEAR, IMAGE_SCALE_LOG]
        )
        scale.setCurrentText(IMAGE_SCALE_LOG)
        QTest.qWait(panel.editor.preview_timer.interval() + 100)
        panel.editor.accept()
        self.assertIsInstance(panel.colorbars()[0].norm, LogNorm)
        self.assertAlmostEqual(panel.data_axes[0].images[0].get_array()[200, 407], 2e5)
        panel.save(self.root / "raw.png")
        self.assertGreater((self.root / "raw.png").stat().st_size, 1000)
        self.w._put_field("energy_min_keV", "29")
        self.w._render_preview()
        self.assertIs(panel.result, raw)
        self.assertEqual(raw.counts.sum(), 22)
        self.assertEqual(self.w.qc["hit_map"].sum(), 0)
        panel.population.setCurrentIndex(0)
        self.assertEqual(panel.settings["color_scale"], IMAGE_SCALE_LOG1P)
        self.assertEqual(len(panel.data_axes[0].patches), 6)
        self.assertIn("keV", panel.data_axes[0].get_title())
        self.w._put_field("energy_min_keV", "13")
        self.w._render_preview()
        np.testing.assert_array_equal(self.w.qc["hit_map"], saved)
        panel.population.setCurrentIndex(1)
        self.assertIs(panel.result, raw)
        self.assertIsInstance(panel.colorbars()[0].norm, LogNorm)
        export_processed_hdf5(second, data, *args)
        compare_hdf5(self, first, second)
        for k, v in before.items():
            np.testing.assert_array_equal(getattr(data, k), v)
        self.w._put_field("time_end_s", "4e-6")
        self.w._render_preview()
        self.assertIsNone(panel.result)
        panel.acq.setCurrentIndex(2)
        panel.run.click()
        self.wait()
        self.assertIn("Rate unavailable", panel.status.text())
        self.assertEqual(panel.quantity.currentIndex(), 0)
        self.assertFalse(panel.quantity.model().item(1).isEnabled())
        self.assertEqual(panel.result.counts.sum(), 0)
