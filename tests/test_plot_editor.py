"""Regression tests for live figure settings and independently movable editors."""

import os
import unittest

if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QDialogButtonBox, QFormLayout

from ui.plot_widget import PlotWidget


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
