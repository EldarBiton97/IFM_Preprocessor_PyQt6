"""Phase 3 occupancy sensitivity; numerical calculations run on main worker."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from PyQt6.QtWidgets import (QWidget,QVBoxLayout,QHBoxLayout,QLabel,QComboBox,QLineEdit,
    QCheckBox,QPushButton,QTableWidget,QTableWidgetItem,QHeaderView,QTabWidget,QPlainTextEdit,
    QFileDialog,QMessageBox,QFormLayout,QDialog,QDialogButtonBox)
from analysis.port_occupancy import SCENARIOS,DEFAULT_WINDOWS_NS,sensitivity_report,save_report

class OccupancyPanel(QWidget):
    def __init__(self, runner, parent=None):
        super().__init__(parent); self.runner=runner; self.data=None; self.report=None; self.busy=False; self.context=None; self.pending_rois=None
        self.title='Localization sensitivity of photon occupancy'; self.xlabel='Integration window (ns)'; self.ylabel='Probability (%)'
        v=QVBoxLayout(self); self.status=QLabel(); self.status.setWordWrap(True); v.addWidget(self.status)
        row=QHBoxLayout(); self.layout_choice=QComboBox(); self.layout_choice.addItems(('Object-out ROI layout','Object-in ROI layout'))
        self.acq=QComboBox(); self.acq.addItem('All acquisitions',None)
        for w in (self.layout_choice,self.acq): row.addWidget(w)
        v.addLayout(row); row=QHBoxLayout(); row.addWidget(QLabel('Port union:')); self.ports=[]
        for p in range(1,7):
            cb=QCheckBox(str(p)); cb.setChecked(True); row.addWidget(cb); self.ports.append(cb); cb.toggled.connect(self.invalidate)
        row.addStretch(); v.addLayout(row)
        form=QFormLayout(); self.margin=QComboBox(); self.windows=QLineEdit(', '.join(f'{w:g}' for w in DEFAULT_WINDOWS_NS)); self.phase=QLineEdit('0')
        form.addRow('Energy margin (keV)',self.margin); form.addRow('Integration windows (ns, comma-separated)',self.windows); form.addRow('Window phase (fraction, 0 ≤ phase < 1)',self.phase); v.addLayout(form)
        row=QHBoxLayout(); self.run=QPushButton('Calculate sensitivity'); self.run.clicked.connect(self.calculate); row.addWidget(self.run)
        self.save=QPushButton('Save aggregate sensitivity JSON…'); self.save.clicked.connect(self.export); row.addWidget(self.save)
        self.labels=QPushButton('Edit plot labels…'); self.labels.clicked.connect(self.edit_labels); row.addWidget(self.labels); v.addLayout(row)
        row=QHBoxLayout(); self.metric=QComboBox(); self.metric.addItems(('P(N=1 | N≥1)','P(N≥2 | N≥1)','P(N=1)')); row.addWidget(self.metric)
        self.log=QCheckBox('Log y-axis'); row.addWidget(self.log); self.curves=[]
        for name in SCENARIOS:
            cb=QCheckBox(name.title()); cb.setChecked(True); row.addWidget(cb); self.curves.append(cb); cb.toggled.connect(self.draw)
        v.addLayout(row); self.tabs=QTabWidget(); v.addWidget(self.tabs,1)
        self.summary=QLabel(); self.summary.setWordWrap(True); v.addWidget(self.summary)
        self.table=QTableWidget(); self.table.setColumnCount(11); self.table.setHorizontalHeaderLabels(('Window (ns)','Scenario','Windows','Empty','N=1','N=2','N≥3','Photons in full bins','P(1|≥1)','P(≥2|≥1)','P(1)'))
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers); self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents); self.tabs.addTab(self.table,'Occupancy counts')
        page=QWidget(); pv=QVBoxLayout(page); self.fig=Figure(figsize=(9,5),constrained_layout=True); self.canvas=FigureCanvasQTAgg(self.fig); pv.addWidget(NavigationToolbar2QT(self.canvas,page)); pv.addWidget(self.canvas,1); self.tabs.addTab(page,'Occupancy sensitivity plot')
        self.notes=QPlainTextEdit(); self.notes.setReadOnly(True); self.tabs.addTab(self.notes,'Guide')
        self.layout_choice.currentIndexChanged.connect(self.layout_changed); self.acq.currentIndexChanged.connect(self.invalidate); self.margin.currentIndexChanged.connect(self.invalidate)
        self.windows.textChanged.connect(self.invalidate); self.phase.textChanged.connect(self.invalidate); self.metric.currentIndexChanged.connect(self.draw); self.log.toggled.connect(self.draw)
        self.set_data(None)

    def set_data(self,data):
        self.data=data; self.report=None; self.context=None
        p=getattr(getattr(data,'localization',None),'ports',None); self.capture=getattr(p,'occupancy',None)
        for w in (self.margin,self.acq): w.blockSignals(True); w.clear()
        self.acq.addItem('All acquisitions',None)
        if self.capture is not None:
            for eps in p.thresholds: self.margin.addItem(f'{eps:g}',float(eps))
            self.margin.setCurrentIndex(int(np.flatnonzero(p.thresholds==data.localization.config.map_threshold_keV)[0]))
            for i in sorted(self.capture.acquisitions): self.acq.addItem(Path(data.t3p_files[i]).name,i)
        for w in (self.margin,self.acq): w.blockSignals(False)
        self.layout_changed(); self.refresh_status()

    def set_pending_rois(self,rois):
        self.pending_rois=rois; self.refresh_status()

    def layout_changed(self,*_):
        p=getattr(getattr(self.data,'localization',None),'ports',None)
        for i,w in enumerate(self.ports):
            defined=p is not None and p.rois.sets[self.layout_choice.currentIndex()][i] is not None
            w.blockSignals(True); w.setEnabled(defined and not self.busy); w.setChecked(defined); w.blockSignals(False)
        self.invalidate()

    def invalidate(self,*_):
        self.report=None; self.render(); self.refresh_status()

    def update_selection(self,context):
        self.context=context; self.refresh_status()

    def set_busy(self,busy):
        self.busy=busy
        for w in (self.layout_choice,self.acq,self.margin,self.windows,self.phase): w.setEnabled(not busy)
        p=getattr(getattr(self.data,'localization',None),'ports',None)
        for i,w in enumerate(self.ports): w.setEnabled(not busy and p is not None and p.rois.sets[self.layout_choice.currentIndex()][i] is not None)
        self.refresh_status()

    def refresh_status(self):
        ok=self.capture is not None
        self.run.setEnabled(ok and not self.busy); self.save.setEnabled(self.report is not None and not self.busy)
        msg='Enable port occupancy capture and load ROIs before reconstruction.'
        if ok:
            c=self.data.localization.config
            msg=f'Captured {self.capture.record_count:,} sparse alternative-category records. Cuts: {c.start_s:.12g}–{c.end_s:.12g} s; {c.energy_min_keV:g}–{c.energy_max_keV:g} keV. Results use captured cuts.'
            if self.pending_rois!=self.data.localization.ports.rois: msg+=' WARNING: pending ROIs differ; reconstruct for new regions.'
            if self.context and not c.matches_selection(self.context['start_s'],self.context['end_s'],self.context['energy_min_keV'],self.context['energy_max_keV']): msg+=' WARNING: current export cuts differ.'
        self.status.setText(msg)

    def calculate(self):
        if self.busy or self.capture is None: return
        try:
            data=self.data; layout=self.layout_choice.currentIndex(); ports=tuple(i+1 for i,w in enumerate(self.ports) if w.isChecked())
            eps=float(self.margin.currentData()); windows=tuple(float(v.strip()) for v in self.windows.text().split(',')); phase=float(self.phase.text()); a=self.acq.currentData(); ids=None if a is None else (a,)
        except Exception as exc: QMessageBox.warning(self,'Occupancy sensitivity',str(exc)); return
        self.report=None; self.render(); self.refresh_status()
        self.runner(lambda progress:sensitivity_report(data,layout,ports,eps,windows,ids,phase,progress),self.finished,'Calculating port occupancy sensitivity…')

    def finished(self,report):
        self.report=report; self.render(); self.refresh_status()

    def render(self):
        r=self.report; self.table.setRowCount(0)
        self.summary.setText('No occupancy sensitivity results yet.' if r is None else 'Captured selection counts: '+ '  |  '.join(f'{s.title()}: {r["photon_counts"][s]:,}' for s in SCENARIOS)+'. Count interval = [strict, inclusive]. Full-window photon counts are listed separately.')
        guide=['Phase 3: detector-local sensitivity only. No event is added, removed or repositioned in production HDF5.',
               'Choose one ROI layout and an explicit port union. All acquisitions use that layout; object-in/out are alternative choices.',
               'Strict: every candidate is in the union. Inclusive: at least one candidate is in the union. Unusable candidates retain nominal membership. Each event is counted once.',
               'The energy margin is not an experimentally calibrated probability. These scenarios are not bounds on conditional photon-number probabilities.',
               'Only captured export cuts are supported. Windows are half-open and nonoverlapping, anchored at the clipped start of each acquisition plus fractional phase. Partial windows are excluded; no acquisition crossing. Empty windows counted analytically.',
               'Acquisitions with missing configured duration are excluded from occupancy, not count intervals. The JSON reports exposure coverage. Aggregate count intervals are for all selected events, not just complete integration windows. Vary phase to test bin-edge sensitivity. No claim of validated timing resolution or photon-number resolution follows from this comparison alone.']
        self.notes.setPlainText('\n\n'.join(guide))
        if r:
            self.summary.setText(self.summary.text() + f' Occupancy exposure coverage: {len(r["occupancy_acquisitions"])}/{len(r["acquisitions"])} acquisitions.')
            self.table.setRowCount(3*len(r['windows']))
            for k,w in enumerate(r['windows']):
                for j,s in enumerate(SCENARIOS):
                    d=w[s]; vals=[f'{w["window_ns"]:g}',s,*[f'{d[x]:,}' for x in ('windows','empty','single','double','three_or_more','photons')],*['n/a' if d[x] is None else f'{100*d[x]:.8f}%' for x in ('p1_given_nonempty','p_ge2_given_nonempty','p1')]]
                    for col,val in enumerate(vals): self.table.setItem(k*3+j,col,QTableWidgetItem(str(val)))
        self.draw()

    def draw(self,*_):
        self.fig.clear(); ax=self.fig.add_subplot(111); r=self.report
        if r:
            key=('p1_given_nonempty','p_ge2_given_nonempty','p1')[self.metric.currentIndex()]
            for s,cb in zip(SCENARIOS,self.curves):
                if cb.isChecked():
                    vals=[np.nan if w[s][key] is None else 100*w[s][key] for w in r['windows']]
                    ax.plot([w['window_ns'] for w in r['windows']],vals,'o-',label=s.title())
            if ax.lines: ax.legend()
            if self.log.isChecked() and any(np.any(np.asarray(line.get_ydata())>0) for line in ax.lines): ax.set_yscale('log')
            ax.set(title=self.title+' — '+self.metric.currentText(),xlabel=self.xlabel,ylabel=self.ylabel); ax.grid(alpha=.2)
        else: ax.text(.5,.5,'Calculate sensitivity to display the curves.',ha='center',va='center',transform=ax.transAxes); ax.set_axis_off()
        self.canvas.draw_idle()

    def edit_labels(self):
        d=QDialog(self); d.setWindowTitle('Plot labels'); f=QFormLayout(d); edits=[QLineEdit(v) for v in (self.title,self.xlabel,self.ylabel)]
        for label,e in zip(('Title','x label','y label'),edits): f.addRow(label,e)
        b=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel); b.accepted.connect(d.accept); b.rejected.connect(d.reject); f.addRow(b)
        if d.exec(): self.title,self.xlabel,self.ylabel=[e.text() for e in edits]; self.draw()

    def export(self):
        if not self.report: return
        path,_=QFileDialog.getSaveFileName(self,'Save aggregate report','port_occupancy_sensitivity.json','JSON (*.json)')
        if path:
            try: save_report(path,self.report)
            except Exception as exc: QMessageBox.warning(self,'Save report',str(exc))
