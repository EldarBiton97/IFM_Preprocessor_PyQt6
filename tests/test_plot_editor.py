"""Regression tests for live figure settings and independently movable editors."""

import os
import unittest
from unittest.mock import patch

if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from matplotlib.colors import LogNorm
from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QDialogButtonBox, QFormLayout, QMessageBox

from analysis.histograms import SENSOR_HEIGHT, SENSOR_WIDTH
from ui.plot_widget import PlotWidget
from ui.plots import (
    IMAGE_SCALE_LINEAR,
    IMAGE_SCALE_LOG,
    IMAGE_SCALE_LOG1P,
    PlotPanel,
    default_plot_styles,
)


class PlotEditorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.plot = PlotWidget()
        self.plot.redraw = self.render
        self.plot.resize(800, 600)
        self.render()
        self.plot.show()
        self.plot.settings_button.click()
        self.editor = self.plot.editor
        self.app.processEvents()
        self.addCleanup(self.plot.close)

    def render(self):
        axis = self.plot.axes(1, 1)[0]
        axis.plot([1, 2], label="Counts")
        axis.legend()
        axis.set(title="Counts by energy", xlabel="Energy", ylabel="Counts")
        self.plot.done()

    def field(self, label):
        for form in self.editor.tabs.findChildren(QFormLayout):
            for i in range(form.rowCount()):
                item = form.itemAt(i, QFormLayout.ItemRole.LabelRole)
                if item and item.widget().text() == label:
                    return form.itemAt(i, QFormLayout.ItemRole.FieldRole)
        self.fail(f"Missing field {label}")

    def wait_for_preview(self):
        QTest.qWait(self.editor.preview_timer.interval() + 100)
        self.assertFalse(self.editor.error.isVisible(), self.editor.error.text())

    def test_increasing_font_grows_rendered_text_and_cancel_restores_it(self):
        title = self.field("Title font (pt)").layout()
        size, linked = (title.itemAt(i).widget() for i in (0, 1))
        global_size = self.field("Panel titles (pt)").widget()
        original = self.plot.data_axes[0].title.get_fontsize()
        self.assertEqual(size.value(), original)
        self.assertTrue(linked.isChecked())
        global_size.stepUp()
        self.wait_for_preview()
        self.assertEqual(size.value(), original + 1)
        self.assertEqual(self.plot.data_axes[0].title.get_fontsize(), size.value())
        before = self.plot.data_axes[0].title.get_window_extent().width
        size.stepUp()
        self.wait_for_preview()
        self.assertFalse(linked.isChecked())
        self.assertEqual(self.plot.data_axes[0].title.get_fontsize(), original + 2)
        self.assertGreater(self.plot.data_axes[0].title.get_window_extent().width, before)
        self.assertTrue(self.editor.isVisible())
        linked.click()
        self.wait_for_preview()
        self.assertEqual(size.value(), global_size.value())
        self.editor.reject()
        self.assertEqual(self.plot.data_axes[0].title.get_fontsize(), original)

    def test_window_moves_separately_and_ok_flushes_pending_edits(self):
        self.assertIsNone(self.editor.parentWidget())
        self.assertFalse(self.editor.isModal())
        self.assertIsNone(self.editor.windowHandle().transientParent())
        before = self.plot.pos()
        self.editor.move(self.editor.pos() + QPoint(30, 20))
        self.app.processEvents()
        self.assertEqual(self.plot.pos(), before)
        self.plot.settings_button.click()
        self.assertIs(self.plot.editor, self.editor)

        size = self.field("Legend font (pt)").layout().itemAt(0).widget()
        size.setValue(25)
        buttons = self.editor.findChild(QDialogButtonBox)
        buttons.button(QDialogButtonBox.StandardButton.Ok).click()
        self.assertIsNone(self.plot.editor)
        self.assertEqual(self.plot.data_axes[0].get_legend().get_texts()[0].get_fontsize(), 25)

    def test_invalid_partial_entry_keeps_last_valid_preview(self):
        limit = self.field("X minimum").widget()
        limit.setText("0.25")
        QTest.keyClick(limit, Qt.Key.Key_Return)
        self.assertTrue(self.editor.isVisible())
        self.wait_for_preview()
        limit.setText("-")
        QTest.qWait(self.editor.preview_timer.interval() + 100)
        self.assertTrue(self.editor.error.isVisible())
        self.assertEqual(self.plot.data_axes[0].get_xlim()[0], 0.25)
        limit.setText("0.5")
        self.wait_for_preview()
        self.assertEqual(self.plot.data_axes[0].get_xlim()[0], 0.5)


class DetectorImageScaleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.hit_map = np.zeros((SENSOR_WIDTH, SENSOR_HEIGHT), dtype=float)
        self.hit_map[10, 20] = 1.0
        self.hit_map[100, 120] = 100.0
        self.style = default_plot_styles()["image"]
        self.context = dict(energy_min_keV=0.0, energy_max_keV=60.0)
        self.panel = PlotPanel("image")
        self.panel.redraw = self.render
        self.panel.resize(800, 600)
        self.render()
        self.panel.show()
        self.panel.settings_button.click()
        self.editor = self.panel.editor
        self.app.processEvents()
        self.addCleanup(self.panel.close)

    def render(self):
        self.panel.render({"hit_map": self.hit_map}, None, self.context, set(), self.style)

    def field(self, label):
        for form in self.editor.tabs.findChildren(QFormLayout):
            for i in range(form.rowCount()):
                item = form.itemAt(i, QFormLayout.ItemRole.LabelRole)
                if item and item.widget().text() == label:
                    return form.itemAt(i, QFormLayout.ItemRole.FieldRole)
        self.fail(f"Missing field {label}")

    def wait_for_preview(self):
        QTest.qWait(self.editor.preview_timer.interval() + 100)
        self.assertFalse(self.editor.error.isVisible(), self.editor.error.text())

    def test_switch_detector_image_scale_between_log1p_log_and_linear(self):
        scale_box = self.field("Color scale").widget()
        label_row = self.field("Colorbar label").widget().layout()
        label_check, label_edit = label_row.itemAt(0).widget(), label_row.itemAt(1).widget()
        vmin_edit = self.field("Color minimum").widget()
        vmax_edit = self.field("Color maximum").widget()

        self.assertEqual(scale_box.currentText(), IMAGE_SCALE_LOG1P)
        image = self.panel.data_axes[0].images[0]
        cb = self.panel.colorbars()[0]
        self.assertNotIsInstance(cb.norm, LogNorm)
        self.assertAlmostEqual(float(image.get_array()[120, 100]), np.log10(101.0))
        self.assertEqual(cb.ax.get_ylabel(), r"$\log_{10}(\mathrm{counts}+1)$")
        self.assertFalse(label_check.isChecked())
        self.assertEqual(label_edit.text(), r"$\log_{10}(\mathrm{counts}+1)$")

        # Switch to pure logarithmic color scale (LogNorm, zeros masked).
        scale_box.setCurrentText(IMAGE_SCALE_LOG)
        self.wait_for_preview()
        image = self.panel.data_axes[0].images[0]
        cb = self.panel.colorbars()[0]
        self.assertIsInstance(cb.norm, LogNorm)
        arr = image.get_array()
        self.assertTrue(np.ma.is_masked(arr[0, 0]))
        self.assertAlmostEqual(float(arr[20, 10]), 1.0)
        self.assertAlmostEqual(float(arr[120, 100]), 100.0)
        self.assertEqual(cb.mappable.get_clim(), (1.0, 100.0))
        self.assertEqual(cb.ax.get_ylabel(), "Counts")
        self.assertEqual(label_edit.text(), "Counts")
        self.assertEqual(vmin_edit.placeholderText(), "1")
        self.assertEqual(vmax_edit.placeholderText(), "100")

        # Switch to linear color scale (unmasked counts).
        scale_box.setCurrentText(IMAGE_SCALE_LINEAR)
        self.wait_for_preview()
        image = self.panel.data_axes[0].images[0]
        cb = self.panel.colorbars()[0]
        self.assertNotIsInstance(cb.norm, LogNorm)
        arr = image.get_array()
        self.assertFalse(np.ma.is_masked(arr[0, 0]))
        self.assertAlmostEqual(float(arr[0, 0]), 0.0)
        self.assertAlmostEqual(float(arr[120, 100]), 100.0)
        self.assertEqual(cb.mappable.get_clim(), (0.0, 100.0))
        self.assertEqual(cb.ax.get_ylabel(), "Counts")
        self.assertEqual(vmin_edit.placeholderText(), "0")
        self.assertEqual(vmax_edit.placeholderText(), "100")

        # Switch back to Log10(counts + 1).
        scale_box.setCurrentText(IMAGE_SCALE_LOG1P)
        self.wait_for_preview()
        cb = self.panel.colorbars()[0]
        self.assertNotIsInstance(cb.norm, LogNorm)
        self.assertEqual(cb.ax.get_ylabel(), r"$\log_{10}(\mathrm{counts}+1)$")
        self.assertEqual(label_edit.text(), r"$\log_{10}(\mathrm{counts}+1)$")
        self.assertEqual(vmin_edit.placeholderText(), "0")

    def test_label_override_persists_and_cancel_restores_scale(self):
        scale_box = self.field("Color scale").widget()
        label_row = self.field("Colorbar label").widget().layout()
        label_check, label_edit = label_row.itemAt(0).widget(), label_row.itemAt(1).widget()

        label_check.setChecked(True)
        label_edit.setText("Photons / pixel")
        scale_box.setCurrentText(IMAGE_SCALE_LOG)
        self.wait_for_preview()
        self.assertEqual(self.panel.colorbars()[0].ax.get_ylabel(), "Photons / pixel")

        label_check.setChecked(False)
        self.wait_for_preview()
        self.assertEqual(self.panel.colorbars()[0].ax.get_ylabel(), "Counts")
        self.assertEqual(label_edit.text(), "Counts")

        self.editor.reject()
        self.assertEqual(self.panel.settings["color_scale"], IMAGE_SCALE_LOG1P)
        self.assertNotIsInstance(self.panel.colorbars()[0].norm, LogNorm)
        self.assertEqual(self.panel.colorbars()[0].ax.get_ylabel(), r"$\log_{10}(\mathrm{counts}+1)$")

    def test_log_scale_rejects_nonpositive_color_limits_and_restore_defaults(self):
        scale_box = self.field("Color scale").widget()
        vmin_edit = self.field("Color minimum").widget()

        scale_box.setCurrentText(IMAGE_SCALE_LINEAR)
        vmin_edit.setText("0")
        self.wait_for_preview()
        self.assertEqual(self.panel.colorbars()[0].mappable.get_clim(), (0.0, 100.0))

        # Switching to Log with vmin=0 fails validation and keeps Linear preview.
        scale_box.setCurrentText(IMAGE_SCALE_LOG)
        QTest.qWait(self.editor.preview_timer.interval() + 100)
        self.assertTrue(self.editor.error.isVisible())
        self.assertNotIsInstance(self.panel.colorbars()[0].norm, LogNorm)

        # Positive vmin succeeds on Log scale.
        vmin_edit.setText("2")
        self.wait_for_preview()
        self.assertIsInstance(self.panel.colorbars()[0].norm, LogNorm)
        self.assertEqual(self.panel.colorbars()[0].mappable.get_clim(), (2.0, 100.0))

        # Restore Defaults resets scale back to Log10(counts + 1).
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            buttons = self.editor.findChild(QDialogButtonBox)
            buttons.button(QDialogButtonBox.StandardButton.RestoreDefaults).click()
        self.assertEqual(self.panel.settings["color_scale"], IMAGE_SCALE_LOG1P)
        self.assertNotIsInstance(self.panel.colorbars()[0].norm, LogNorm)

    def test_log_scale_handles_empty_and_uniform_hit_maps(self):
        scale_box = self.field("Color scale").widget()
        scale_box.setCurrentText(IMAGE_SCALE_LOG)
        self.wait_for_preview()

        # All zeros should render cleanly with LogNorm and a notice text.
        self.hit_map[:] = 0.0
        self.render()
        cb = self.panel.colorbars()[0]
        self.assertIsInstance(cb.norm, LogNorm)
        self.assertEqual(cb.mappable.get_clim(), (1.0, 10.0))
        self.assertTrue(
            any("No positive counts" in t.get_text() for t in self.panel.data_axes[0].texts)
        )

        # Single uniform positive count should avoid degenerate LogNorm limits.
        self.hit_map[5, 5] = 1.0
        self.render()
        cb = self.panel.colorbars()[0]
        self.assertIsInstance(cb.norm, LogNorm)
        self.assertEqual(cb.mappable.get_clim(), (1.0, 10.0))
        self.assertFalse(
            any("No positive counts" in t.get_text() for t in self.panel.data_axes[0].texts)
        )
