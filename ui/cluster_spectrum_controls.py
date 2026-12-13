"""Scrollable exact-size curve selection and frequency table for Energy spectrum."""
from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap
from ui.energy_spectrum import curve_style
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, QCheckBox,
    QPushButton, QTableWidget, QTableWidgetItem, QHeaderView, QAbstractItemView)


class ClusterSpectrumControls(QWidget):
    changed = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._choices = {}
        self._sizes = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)
        row = QHBoxLayout()
        self.total = QCheckBox('Total spectrum')
        self.total.setChecked(True)
        self.log = QCheckBox('Log counts')
        self.all = QPushButton('Select all sizes')
        self.none = QPushButton('Clear all sizes')
        for widget in (self.total, self.log, self.all, self.none):
            row.addWidget(widget)
        row.addStretch(1)
        layout.addLayout(row)
        self.summary = QLabel('Reconstruct to discover all cluster sizes.')
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(['Plot / hits', 'Dataset count', 'Dataset %',
            'Time-cut count', 'Time-cut %', 'Selected count', 'Selected %'])
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setMinimumHeight(115)
        layout.addWidget(self.table, 1)
        hint = QLabel('Sizes count constituent hits, not necessarily distinct pixels. Dataset/time-cut counts include invalid energies; selected counts use the current export cuts. Percentages use each column population as denominator.')
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.total.toggled.connect(lambda _: self.changed.emit())
        self.log.toggled.connect(lambda _: self.changed.emit())
        self.all.clicked.connect(lambda: self._set_all(True))
        self.none.clicked.connect(lambda: self._set_all(False))
        self.table.itemChanged.connect(self._item_changed)

    def reset_sizes(self):
        self._choices.clear()
        self._sizes = []
        self.table.blockSignals(True)
        self.table.setRowCount(0)
        self.table.blockSignals(False)
        self.summary.setText('Reconstruct to discover all cluster sizes.')

    def set_spectra(self, exact):
        rows = exact['rows']
        self.table.blockSignals(True)
        self.table.setRowCount(len(rows))
        self._sizes = [r['size'] for r in rows]
        for i, row in enumerate(rows):
            k = row['size']
            # Start with the low-order individual spectra; rare sizes remain
            # available without making the initial legend unreadable.
            checked = self._choices.setdefault(k, k in (1, 2, 3))
            item = QTableWidgetItem(str(k))
            color, linestyle = curve_style(k)
            pixmap = QPixmap(26, 12)
            pixmap.fill(Qt.GlobalColor.transparent)
            painter = QPainter(pixmap)
            pen = QPen(QColor(color))
            pen.setWidth(2)
            pen.setStyle({'-': Qt.PenStyle.SolidLine, '--': Qt.PenStyle.DashLine,
                          ':': Qt.PenStyle.DotLine, '-.': Qt.PenStyle.DashDotLine}[linestyle])
            painter.setPen(pen)
            painter.drawLine(1, 6, 25, 6)
            painter.end()
            item.setIcon(QIcon(pixmap))
            item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
            self.table.setItem(i, 0, item)
            for col, prefix in ((1, 'dataset'), (3, 'time'), (5, 'selected')):
                n, frac = row[prefix+'_count'], row[prefix+'_fraction']
                count = QTableWidgetItem(f'{n:,}')
                # Significant figures preserve visibility of extremely rare sizes.
                percent = QTableWidgetItem('—' if frac is None else f'{100*frac:.6g}%')
                for j, cell in ((col, count), (col+1, percent)):
                    cell.setFlags(Qt.ItemFlag.ItemIsEnabled)
                    cell.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                    self.table.setItem(i, j, cell)
        self.table.blockSignals(False)
        def show(value): return '—' if value is None else str(value)
        self.summary.setText(f'Observed sizes: {len(rows):,} | Largest (hits): dataset '
            f'{show(exact["largest_dataset_size"])}, time cut {show(exact["largest_time_size"])}, '
            f'energy/time selected {show(exact["largest_selected_size"])}')

    def _item_changed(self, item):
        if item.column() == 0:
            self._choices[self._sizes[item.row()]] = item.checkState() == Qt.CheckState.Checked
            self.changed.emit()

    def _set_all(self, checked):
        self.table.blockSignals(True)
        for i, k in enumerate(self._sizes):
            self._choices[k] = checked
            self.table.item(i, 0).setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
        self.table.blockSignals(False)
        self.changed.emit()

    def shown_curves(self):
        curves = {f'size:{k}' for k in self._sizes if self._choices.get(k, False)}
        if self.total.isChecked():
            curves.add('total')
        return curves
