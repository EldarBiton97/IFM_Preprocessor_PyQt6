"""Exercise the real MainWindow worker and plot/editor integration offscreen."""
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QFileDialog

from core.reconstruction import process_dataset
from test_pair_timing import BOXES
from test_window_sensitivity import synthetic_files
from ui.main_window import MainWindow


class PairPanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        xml, paths = synthetic_files(self.root)
        data = process_dataset(tmp.name, str(xml), 169., 280., selected_files=paths, cpu_workers=1)
        self.w = MainWindow(calibration_path=str(xml))
        self.addCleanup(self.w.close)
        self.w._on_reconstructed(data)
        self.w._render_preview()

    def wait(self):
        deadline = time.monotonic() + 20
        while self.w._running_thread is not None and time.monotonic() < deadline:
            QTest.qWait(10)
        self.assertIsNone(self.w._running_thread)

    def test_thread_cache_markers_plot_and_numerical_export(self):
        for panel in self.w.pair_panels:
            panel.run.click()
            self.wait()
            cached = panel.report
            self.assertIsNotNone(cached)
            panel.log_x.setChecked(True)
            panel.mode.setCurrentIndex(1)
            panel.active_window.setChecked(False)
            panel.active_window.setChecked(True)
            if not panel.raw:
                panel.reference.setChecked(True)
                panel.overlay.setChecked(True)
                panel.mode.setCurrentIndex(2)
            ax = panel.plot.data_axes[0]
            self.assertEqual(ax.get_xscale(), "log")
            lines = {line.get_gid(): line for line in ax.lines}
            self.assertEqual(lines["Active window"].get_xdata()[0], 169.)
            if not panel.raw:
                self.assertEqual(lines["Maximum span"].get_xdata()[0], 280.)
                self.assertEqual(lines["Reference"].get_xdata()[0], 20.)
            panel.mode.setCurrentIndex(0)
            panel.curves.item(0).setCheckState(Qt.CheckState.Unchecked)
            self.assertIs(panel.report, cached)
            self.assertFalse(any(line.get_gid() == "pairs-" + panel.curves.item(0).text()
                                 for line in panel.plot.data_axes[0].lines))
            panel.curves.item(0).setCheckState(Qt.CheckState.Checked)
            panel.plot.save(self.root / "plot.png")
            self.assertGreater((self.root / "plot.png").stat().st_size, 1000)
            path = self.root / "pairs.json"
            with patch.object(QFileDialog, "getSaveFileName", return_value=(str(path), "JSON")):
                panel.save.click()
                self.wait()
            self.assertEqual(json.loads(path.read_text())["schema"], cached["schema"])
            panel.maximum.setText("20000")
            self.assertIsNone(panel.report)
            self.assertFalse(panel.save.isEnabled())

    def test_independent_layout_custom_union_and_cancel(self):
        path = self.root / "ports.json"
        boxes = list(BOXES)
        boxes[3], boxes[5] = (10, 12, 10, 12), (20, 22, 20, 22)
        path.write_text(json.dumps(dict(format="IFM port ROIs", version=1, shared=False,
                                        geometry=[512, 256], rois={"out": boxes, "in": boxes[::-1]})))
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(path), "JSON")):
            self.w._choose_port_rois()
        panel = self.w.raw_pairs
        controls = panel.regions
        self.assertEqual(controls.layout_choice.currentIndex(), -1)
        controls.layout_choice.setCurrentIndex(1)
        controls.uncheck()
        controls.list.item(7).setCheckState(Qt.CheckState.Checked)
        self.assertEqual(controls.selection()[0].bounds, (boxes[4], boxes[1]))
        controls.rect.setText("10,12,10,12")
        controls.add_rectangle()
        controls.combine.setCurrentIndex(2)
        panel.run.click()
        self.assertTrue(panel.cancel.isEnabled())
        panel.cancel.click()
        self.wait()
        self.assertIsNone(panel.report)
        panel.run.click()
        self.wait()
        self.assertEqual(panel.report["layout"], "in")
        self.assertEqual(len(panel.report["series"]), 3)
        self.w._clear_port_rois()
        self.assertIsNone(panel.report)
