"""Full Qt worker paths and diagnostic plot smoke tests with synthetic files."""

import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QFileDialog, QMessageBox
from test_loading import layout
from test_window_sensitivity import synthetic_files

from core.reconstruction import process_dataset
from ui.main_window import MainWindow


class DiagnosticPanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        xml, paths = synthetic_files(self.root)
        self.w = MainWindow(calibration_path=str(xml))
        self.addCleanup(self.w.close)
        self.w._on_reconstructed(
            process_dataset(tmp.name, str(xml), 185.0, 250.0, cpu_workers=1, selected_files=paths)
        )
        self.w._render_preview()
        self.w.dead_time_panel.set_pending_rois(layout())
        self.w.photon_pairs.set_pending_rois(layout())
        self.critical = self.enterContext(patch.object(QMessageBox, "critical"))

    def wait(self):
        end = time.monotonic() + 30
        while self.w._running_thread and time.monotonic() < end:
            QTest.qWait(10)
        self.assertIsNone(self.w._running_thread)
        self.critical.assert_not_called()

    def test_raw_spots_pixel_comparison_export(self):
        panel = self.w.dead_time_panel
        panel.layout_choice.setCurrentIndex(1)
        panel.segment.setText("1e-6")
        panel.run.click()
        panel.cancel.click()
        self.wait()
        self.assertIsNone(panel.report)
        panel.run.click()
        self.wait()
        self.assertIsNotNone(panel.report)
        panel.spot.peak.click()
        self.assertEqual(panel.coords["x"].text(), "10")
        panel.inspect.click()
        self.wait()
        self.assertEqual(panel.pixel.report["hits"], 4)
        for view in (panel.spot, panel.pixel):
            view.log_x.setChecked(True)
            view.log_y.setChecked(True)
            for i in range(view.kind.count()):
                view.kind.setCurrentIndex(i)
                view.plot.canvas.draw()
                self.assertTrue(view.plot.settings_button.isEnabled())
            path = self.root / "table.csv"
            with patch.object(QFileDialog, "getSaveFileName", return_value=(str(path), "CSV (*.csv)")):
                view.save.click()
                self.wait()
            self.assertGreater(path.stat().st_size, 20)
        path = self.root / "report.json"
        with patch.object(QFileDialog, "getSaveFileName", return_value=(str(path), "JSON (*.json)")):
            panel.save.click()
            self.wait()
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(path), "JSON")):
            for i in range(2):
                panel.comparison.load(i)
                self.wait()
        self.assertTrue(panel.comparison.result["same_pixel"])
        panel.comparison.use[0].click()
        self.assertEqual(panel.tabs.currentWidget(), panel.pixel)
        panel.fields["overhead_ns"].setText("500")
        self.assertIsNone(panel.pixel.report)
        self.assertIsNone(panel.report)

    def test_signed_and_model_views(self):
        panel = self.w.photon_pairs
        panel.regions.layout_choice.setCurrentIndex(0)
        panel.exclusive.setChecked(True)
        panel.run.click()
        self.wait()
        self.assertIn("companions", panel.report)
        self.assertIn("accompanied", panel.summary.toPlainText())
        panel.mode.setCurrentIndex(2)
        panel.log_x.setChecked(True)
        self.assertEqual(panel.plot.data_axes[0].get_xscale(), "symlog")
        panel.ratio.canvas.draw()
        panel.blocked.inputs["flux"].setText("1000")
        panel.blocked.run.click()
        panel.blocked.kind.setCurrentIndex(1)
        panel.blocked.plot.canvas.draw()
        self.assertIn("maximum_hz", panel.blocked.report["limits"][0])
        panel.cross_fields["window_ns"].setText("21")
        self.assertIsNone(panel.report)
