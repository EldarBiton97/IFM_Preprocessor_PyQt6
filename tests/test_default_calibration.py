"""Regression tests for default calibration XML selection and startup loading."""

import base64
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PyQt6.QtWidgets import QApplication, QMainWindow

import calibration_matrix_analyzer as cma
import ui.main_window as main_window_mod


EXPECTED_DEFAULT = "/mnt/data/eldar/Eldar_IFM/AdvaPIX-D04-W0126-2.xml"


def write_minimal_calibration_xml(path: Path) -> Path:
    a = np.ones(131_072, dtype=np.float64)
    z = np.zeros_like(a)
    body = "".join(
        f"<calib{k}>{base64.b64encode(v.tobytes()).decode()}</calib{k}>"
        for k, v in zip("abct", (a, z, z, z))
    )
    path.write_text(f"<root>{body}</root>", encoding="utf-8")
    return path


class DefaultCalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_default_calibration_constants(self):
        self.assertEqual(main_window_mod.DEFAULT_CALIBRATION_PATH, EXPECTED_DEFAULT)
        self.assertEqual(cma.DEFAULT_CALIBRATION_PATH, EXPECTED_DEFAULT)

    def test_resolve_initial_xml(self):
        with tempfile.TemporaryDirectory() as tmp:
            xml = write_minimal_calibration_xml(Path(tmp) / "calib.xml")
            missing = str(Path(tmp) / "missing.xml")

            self.assertEqual(cma.resolve_initial_xml(None, default_path=str(xml)), str(xml))
            self.assertIsNone(cma.resolve_initial_xml(None, default_path=missing))
            self.assertEqual(cma.resolve_initial_xml("/explicit/file.xml", default_path=str(xml)),
                             "/explicit/file.xml")
            self.assertIsNone(cma.resolve_initial_xml("", default_path=str(xml)))

    def test_main_window_uses_default_calibration_when_present(self):
        with tempfile.TemporaryDirectory() as tmp:
            xml = write_minimal_calibration_xml(Path(tmp) / "AdvaPIX-D04-W0126-2.xml")
            with mock.patch.object(main_window_mod, "DEFAULT_CALIBRATION_PATH", str(xml)):
                window = main_window_mod.MainWindow()
                self.addCleanup(window.close)
                self.assertEqual(window.calibration_path, str(xml.resolve()))
                self.assertEqual(window.calibration_label.text(), f"Calibration: {xml.name}")
                self.assertEqual(window.calibration_label.toolTip(), str(xml.resolve()))
                self.assertIn(str(xml.resolve()), window.summary_box.toPlainText())

    def test_main_window_handles_missing_default_calibration(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = str(Path(tmp) / "does_not_exist.xml")
            with mock.patch.object(main_window_mod, "DEFAULT_CALIBRATION_PATH", missing):
                window = main_window_mod.MainWindow()
                self.addCleanup(window.close)
                self.assertEqual(window.calibration_path, "")
                self.assertEqual(window.calibration_label.text(), "No calibration XML selected")

    def test_main_window_explicit_calibration_overrides_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            default_xml = write_minimal_calibration_xml(Path(tmp) / "default.xml")
            explicit_xml = write_minimal_calibration_xml(Path(tmp) / "explicit.xml")
            with mock.patch.object(main_window_mod, "DEFAULT_CALIBRATION_PATH", str(default_xml)):
                window = main_window_mod.MainWindow(calibration_path=str(explicit_xml))
                self.addCleanup(window.close)
                self.assertEqual(window.calibration_path, str(explicit_xml.resolve()))
                self.assertEqual(window.calibration_label.text(), f"Calibration: {explicit_xml.name}")

    def test_analyzer_gui_loads_default_calibration_on_startup(self):
        with tempfile.TemporaryDirectory() as tmp:
            xml = write_minimal_calibration_xml(Path(tmp) / "AdvaPIX-D04-W0126-2.xml")
            with mock.patch.object(cma, "DEFAULT_CALIBRATION_PATH", str(xml)), \
                 mock.patch.object(QApplication, "exec", lambda _self: 0):
                before = set(QApplication.topLevelWidgets())
                rc = cma.run_gui()
                created = [
                    w for w in QApplication.topLevelWidgets()
                    if w not in before and isinstance(w, QMainWindow)
                ]
                for w in created:
                    self.addCleanup(w.close)
                self.assertEqual(rc, 0)
                self.assertEqual(len(created), 1)
                win = created[0]
                self.assertIsNotNone(win.coeff)
                self.assertEqual(win.meta["path"], str(xml))
                self.assertEqual(win.path.text(), str(xml))


if __name__ == "__main__":
    unittest.main()
