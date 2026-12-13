"""Phase 1 localization viewer. All plotted values are read-only aggregates."""
from __future__ import annotations

from pathlib import Path
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, QComboBox,
    QCheckBox, QTabWidget, QPushButton, QPlainTextEdit, QFileDialog, QMessageBox,
    QDialog, QDialogButtonBox, QFormLayout, QLineEdit)
from analysis.localization_diagnostics import (GROUPS, POPULATIONS, ALL, USABLE,
    COMPETING, REPEAT, EXTRA, TIE2, TIE3, TIE4, OVERFLOW, FRACTION)

PLOTS = ('Energy margin', 'Cumulative margin', 'Maximum-energy fraction',
         'Ambiguity map', 'Ambiguity by cluster size')
DEFAULT_LABELS = (
    ('Localization energy margin', 'Maximum − second distinct-pixel energy (keV)', 'Clusters'),
    ('Cumulative localization ambiguity', 'Energy margin (keV)', 'Clusters below threshold (%)'),
    ('Maximum-energy fraction', 'Largest individual hit energy / cluster energy', 'Clusters'),
    ('Ambiguous cluster locations', 'Detector x (pixel)', 'Detector y (pixel)'),
    ('Ambiguity by cluster hit count', 'Cluster hit count', 'Ambiguous competing clusters (%)'),
)


class LocalizationPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.audit = None
        self.data = None
        self.labels = [list(v) for v in DEFAULT_LABELS]
        layout = QVBoxLayout(self)
        self.status = QLabel('Enable localization capture in the sidebar and reconstruct.')
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        row = QHBoxLayout()
        self.population = QComboBox(); self.population.addItems(POPULATIONS); self.population.setCurrentIndex(1)
        row.addWidget(self.population)
        self.log = QCheckBox('Log counts'); self.log.setChecked(True); row.addWidget(self.log)
        row.addWidget(QLabel('Threshold (keV):'))
        self.threshold = QComboBox(); row.addWidget(self.threshold)
        row.addStretch(1)
        self.settings = QPushButton('Edit plot labels…'); row.addWidget(self.settings)
        self.save = QPushButton('Save localization JSON…'); row.addWidget(self.save)
        layout.addLayout(row)
        groups = QHBoxLayout(); groups.addWidget(QLabel('Curves:'))
        self.checks = []
        for name in GROUPS:
            cb = QCheckBox(name); cb.setChecked(True); groups.addWidget(cb); self.checks.append(cb)
            cb.toggled.connect(self.redraw)
        groups.addStretch(1); layout.addLayout(groups)
        self.tabs = QTabWidget(); layout.addWidget(self.tabs, 1)
        self.figures, self.canvases = [], []
        for title in PLOTS:
            page = QWidget(); v = QVBoxLayout(page)
            fig = Figure(figsize=(9, 6), constrained_layout=True, dpi=100)
            canvas = FigureCanvasQTAgg(fig)
            v.addWidget(NavigationToolbar2QT(canvas, page)); v.addWidget(canvas, 1)
            self.figures.append(fig); self.canvases.append(canvas); self.tabs.addTab(page, title)
        self.notes = QPlainTextEdit(); self.notes.setReadOnly(True); self.tabs.addTab(self.notes, 'Summary / guide')
        self.population.currentIndexChanged.connect(self.redraw)
        self.threshold.currentIndexChanged.connect(self.redraw)
        self.log.toggled.connect(self.redraw)
        self.tabs.currentChanged.connect(self.redraw)
        self.settings.clicked.connect(self.edit_labels); self.save.clicked.connect(self.save_report)
        self.set_data(None)

    def set_data(self, data):
        self.data = data
        self.audit = getattr(data, 'localization', None)
        self.threshold.blockSignals(True); self.threshold.clear()
        if self.audit is not None:
            c = self.audit.config
            for t in c.thresholds:
                self.threshold.addItem(f'{t:g}', float(t))
            self.threshold.setCurrentIndex(int(np.flatnonzero(c.thresholds == c.map_threshold_keV)[0]))
        self.threshold.blockSignals(False)
        self.save.setEnabled(self.audit is not None)
        self.update_selection(None)
        self.redraw()

    def update_selection(self, context):
        if self.audit is None:
            self.status.setText('Enable localization capture in the sidebar and reconstruct. No localization data captured.')
            return
        c = self.audit.config
        text = (f'Captured selection: {c.start_s:.12g}–{c.end_s:.12g} s, '
                f'{c.energy_min_keV:g}–{c.energy_max_keV:g} keV (inclusive). '
                f'Map threshold: {c.map_threshold_keV:g} keV. No photon positions are changed.')
        if context is not None and not c.matches_selection(context['start_s'], context['end_s'],
                context['energy_min_keV'], context['energy_max_keV']):
            text += ' WARNING: current preview/export cuts differ; these diagnostics describe the captured cuts only. Reconstruct to update.'
        self.status.setText(text)

    def redraw(self, *_):
        k = self.tabs.currentIndex()
        if k == len(PLOTS):
            self.render_summary(); return
        if k < 0: return
        fig = self.figures[k]; fig.clear(); ax = fig.add_subplot(111)
        if self.audit is None:
            ax.text(.5,.5,'No localization diagnostics captured',ha='center',va='center',transform=ax.transAxes)
            ax.set_axis_off(); self.canvases[k].draw_idle(); return
        p = self.population.currentIndex(); c = self.audit.config
        totals, near, margins, fractions, maps = self.audit.state
        selected = [i for i, cb in enumerate(self.checks) if cb.isChecked()]
        legend = False
        if k == 0:
            for g in selected:
                if totals[p,g,COMPETING]:
                    ax.stairs(margins[p,g], c.margin_edges, label=GROUPS[g]); legend=True
            ax.text(.99,.98,f'Overflow ≥ {c.margin_max_keV:g} keV: {int(totals[p,selected,OVERFLOW].sum()):,}',
                    transform=ax.transAxes, ha='right', va='top', fontsize=9)
        elif k == 1:
            for g in selected:
                n = totals[p,g,COMPETING]
                if n:
                    # Counts at positive bin edges are P(margin < edge); exact
                    # inclusive threshold markers are separately calculated.
                    line, = ax.plot(c.margin_edges, 100*np.r_[near[p,g,0], np.cumsum(margins[p,g])]/n,
                                    label=GROUPS[g], drawstyle='steps-post'); legend=True
                    ax.scatter(c.thresholds, 100*near[p,g]/n, s=20, color=line.get_color(), zorder=3)
            ax.set_ylim(0,101)
            ax.text(.99,.02,'Steps: binned < edge; dots: exact ≤ threshold',transform=ax.transAxes,ha='right',fontsize=9)
        elif k == 2:
            edges = np.linspace(0,1,c.fraction_bins+1)
            for g in selected:
                if totals[p,g,FRACTION]:
                    ax.stairs(fractions[p,g],edges,label=GROUPS[g]); legend=True
            ax.set_xlim(0,1)
        elif k == 3:
            from matplotlib.colors import LogNorm
            image = maps[p]
            norm = LogNorm(vmin=1,vmax=max(2,int(image.max()))) if self.log.isChecked() and image.max()>0 else None
            values = np.ma.masked_equal(image,0) if norm else image
            im = ax.imshow(values,origin='lower',interpolation='nearest',aspect='equal',cmap='viridis',norm=norm)
            fig.colorbar(im,ax=ax,label='Ambiguous cluster count')
            ax.axvline(255.5,color='grey',ls='--',lw=.8)
            ax.text(.01,.98,f'All hit-count groups; ≤ {c.map_threshold_keV:g} keV; nominal positions',
                    transform=ax.transAxes,va='top',fontsize=9,bbox=dict(facecolor='white',alpha=.85,edgecolor='none'))
        else:
            t = self.threshold.currentIndex()
            if t >= 0:
                vals = [100*near[p,g,t]/totals[p,g,COMPETING] if totals[p,g,COMPETING] else np.nan for g in selected]
                ax.bar([GROUPS[g] for g in selected],vals)
                for i,(g,v) in enumerate(zip(selected,vals)):
                    if np.isfinite(v): ax.annotate(f'{int(near[p,g,t]):,}/{int(totals[p,g,COMPETING]):,}',(i,v),xytext=(0,4),textcoords='offset points',ha='center',fontsize=8)
                ax.set_ylim(0,max(1,1.2*max((v for v in vals if np.isfinite(v)),default=0)))
                ax.text(.98,.98,f'ΔE ≤ {c.thresholds[t]:g} keV',transform=ax.transAxes,ha='right',va='top')
        if k in (0,2) and self.log.isChecked() and any(np.any((margins if k==0 else fractions)[p,g]>0) for g in selected):
            ax.set_yscale('log')
        if legend: ax.legend(fontsize=9,loc='best')
        if k != 3: ax.grid(alpha=.2)
        title,xlabel,ylabel = self.labels[k]
        ax.set(title=title,xlabel=xlabel,ylabel=ylabel)
        self.canvases[k].draw_idle()

    def render_summary(self):
        if self.audit is None:
            self.notes.setPlainText('No localization diagnostics captured.'); return
        report = self.audit.report(); p = self.population.currentIndex()
        pop = report['populations'][p]; lines = [pop['population'],
            f"Clusters: {pop['total_clusters']:,}; eligible distinct-pixel competitions: {pop['total_competing']:,}; exact ties: {pop['exact_ties']:,}", '']
        for row in pop['groups']:
            lines.extend([row['group'], f"  Clusters: {row['clusters']:,}; fully usable: {row['fully_usable']:,}; competing: {row['competing_distinct_pixels']:,}",
                f"  Exact ties (2 / 3 / 4+ distinct maximum-energy pixels): {row['exact_ties_2']:,} / {row['exact_ties_3']:,} / {row['exact_ties_4plus']:,}",
                f"  Repeated-pixel clusters: {row['repeated_pixel_clusters']:,}; extra hits: {row['extra_repeated_hits']:,}"])
            for t,n,percent,all_pct in zip(report['thresholds_keV'],row['near_counts'],row['near_percent_of_competing'],row['near_percent_of_all_clusters']):
                pct = 'n/a' if percent is None else f'{percent:.6g}%'
                all_text = 'n/a' if all_pct is None else f'{all_pct:.6g}%'
                lines.append(f'  ΔE ≤ {t:g} keV: {n:,} ({pct} of competing; {all_text} of all in group)')
            lines.append('')
        lines += ['Interpretation / limitations:', *report['notes'], '',
                  'Thresholds, capture bin widths and map threshold are set before reconstruction. Change them and reconstruct again. Curve visibility, selected population, bar threshold and log display are live controls. The map combines all hit-count groups at its captured threshold.']
        self.notes.setPlainText('\n'.join(lines))

    def edit_labels(self):
        k = self.tabs.currentIndex()
        if k >= len(PLOTS): return
        dialog = QDialog(self); dialog.setWindowTitle(PLOTS[k]+' labels'); form = QFormLayout(dialog)
        entries = [QLineEdit(v) for v in self.labels[k]]
        for label,entry in zip(('Title','X label','Y label'),entries): form.addRow(label,entry)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept); buttons.rejected.connect(dialog.reject); form.addRow(buttons)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.labels[k] = [v.text().replace(r'\n','\n') for v in entries]; self.redraw()

    def save_report(self):
        if self.audit is None: return
        path,_ = QFileDialog.getSaveFileName(self,'Save phase 1 localization report',
            str(Path(self.data.source_folder)/'localization_diagnostics.json'),'JSON files (*.json)')
        if path:
            try: self.audit.save_report(path, self.data)
            except Exception as exc: QMessageBox.warning(self,'Save failed',str(exc))
