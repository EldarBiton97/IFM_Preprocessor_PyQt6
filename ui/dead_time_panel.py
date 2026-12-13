"""Phase 6 raw hit diagnostics, executed by the existing background worker."""
from pathlib import Path
import numpy as np
from matplotlib.figure import Figure
from matplotlib.colors import LogNorm
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from PyQt6.QtWidgets import (QWidget,QVBoxLayout,QHBoxLayout,QLabel,QComboBox,QLineEdit,QCheckBox,QPushButton,QPlainTextEdit,QTabWidget,QFormLayout,QFileDialog,QMessageBox,QDialog,QDialogButtonBox)
from analysis.dead_time_diagnostics import DeadTimeConfig,dead_time_report,save_report

class DeadTimePanel(QWidget):
    def __init__(self,runner,parent=None):
        super().__init__(parent); self.runner=runner; self.data=None; self.context=None; self.rois=None; self.report=None; self.busy=False; self.labels={}
        v=QVBoxLayout(self); self.status=QLabel(); self.status.setWordWrap(True); v.addWidget(self.status)
        row=QHBoxLayout(); self.acq=QComboBox(); self.acq.addItem('All acquisitions',None); row.addWidget(self.acq); self.population=QComboBox(); self.population.addItems(('Full raw exposure','Preview time cut (no energy cut)')); row.addWidget(self.population); v.addLayout(row)
        form=QFormLayout(); self.fields={}
        for key,label,val in [('overhead_ns','Fixed recovery overhead (ns)','475'),('tot_tick_ns','Raw ToT clock tick (ns)','25'),('gap_bin_ns','Same-pixel gap bin (ns)','25'),('gap_max_ns','Gap histogram maximum (ns)','10000'),('tolerance_ns','Timing tolerance for short-gap flags (ns)','3.125')]:
            w=QLineEdit(val); self.fields[key]=w; form.addRow(label,w); w.textChanged.connect(self.invalidate)
        v.addLayout(form); row=QHBoxLayout(); self.run=QPushButton('Calculate raw hit diagnostics'); self.run.clicked.connect(self.calculate); row.addWidget(self.run); self.save=QPushButton('Save report JSON…'); self.save.clicked.connect(self.export); row.addWidget(self.save); edit=QPushButton('Edit plot labels…'); edit.clicked.connect(self.edit_labels); row.addWidget(edit); v.addLayout(row)
        row=QHBoxLayout(); self.kind=QComboBox(); self.kind.addItems(('Same-pixel inter-hit gaps','Raw hit counts','Raw hit rate','Modeled busy fraction','Busy-overlap flags','Estimated lost pixel hits','Model-eligible exposure')); row.addWidget(self.kind); self.log=QCheckBox('Log count / color scale'); self.log.setChecked(True); row.addWidget(self.log); v.addLayout(row)
        tabs=QTabWidget(); v.addWidget(tabs,1); page=QWidget(); pv=QVBoxLayout(page); self.fig=Figure(figsize=(9,5),constrained_layout=True); self.canvas=FigureCanvasQTAgg(self.fig); pv.addWidget(NavigationToolbar2QT(self.canvas,page)); pv.addWidget(self.canvas,1); tabs.addTab(page,'Plots'); self.summary=QPlainTextEdit(); self.summary.setReadOnly(True); tabs.addTab(self.summary,'Counts / ports / model'); guide=QPlainTextEdit(); guide.setReadOnly(True); guide.setPlainText('Raw hits occupy electronics regardless of reconstructed photon energy. This diagnostic rereads original T3P data using the unchanged reader. All configured exposure or current time cut; no energy cut. Same-pixel gaps use the previous raw hit, including pre-cut hits. The nominal model is ToT × 25 ns + 475 ns (Poikela et al., JINST 9 C05013); adjustable, not a measured recovery curve. Busy time is the union of clipped assumed busy intervals. No state crosses acquisitions. Missing exposure means counts only. Loss proxy per pixel/acquisition = observed hits × busy fraction / (1 − busy fraction), assuming stationary independent Poisson would-be pixel triggers and nonparalyzable response. Overlaps beyond tolerance and saturated ToT occurring before the selected interval ends, including pre-cut history, suppress the loss estimate for the affected pixel/acquisition. Coverage is reported. This is not lost photons, not an efficiency correction, and not proof of PNR. Synchrotron bunching, charge sharing, threshold, timestamp error and readout losses are not modeled.'); tabs.addTab(guide,'Guide')
        self.acq.currentIndexChanged.connect(self.invalidate); self.population.currentIndexChanged.connect(self.render); self.kind.currentIndexChanged.connect(self.draw); self.log.toggled.connect(self.draw); self.invalidate()
    def set_data(self,data):
        self.data=data; self.context=None; self.acq.blockSignals(True); self.acq.clear(); self.acq.addItem('All acquisitions',None)
        if data is not None:
            for i,p in enumerate(data.t3p_files): self.acq.addItem(Path(p).name,i)
        self.acq.blockSignals(False); self.invalidate()
    def set_pending_rois(self,rois): self.rois=rois; self.invalidate()
    def update_selection(self,context):
        c=None if context is None else {k:context[k] for k in ('start_s','end_s')}
        if c!=self.context: self.context=c; self.invalidate()
    def set_busy(self,busy):
        self.busy=busy
        for w in (*self.fields.values(),self.acq): w.setEnabled(not busy)
        self.refresh()
    def refresh(self):
        ready=self.data is not None and self.context is not None; self.run.setEnabled(ready and not self.busy); self.save.setEnabled(self.report is not None and not self.busy)
        self.status.setText('Rereads raw T3P hits; no photon energy cut. '+(f'Preview time cut: {self.context["start_s"]:.12g}–{self.context["end_s"]:.12g} s.' if ready else 'Reconstruct and update preview first.')+(' ROI summaries enabled.' if self.rois is not None else ' No ROI file loaded.'))
    def invalidate(self,*_): self.report=None; self.render(); self.refresh()
    def calculate(self):
        if self.busy or self.data is None or self.context is None:return
        try:
            cfg=DeadTimeConfig(**self.context,**{k:float(w.text()) for k,w in self.fields.items()}); cfg.edges(); a=self.acq.currentData(); ids=None if a is None else (a,); data=self.data; rois=self.rois
        except Exception as exc: QMessageBox.warning(self,'Dead time',str(exc)); return
        self.invalidate(); self.runner(lambda progress:dead_time_report(data,cfg,rois,ids,progress),self.finished,'Reading raw hits for dead-time diagnostics…')
    def finished(self,r): self.report=r; self.render(); self.refresh()
    def render(self,*_):
        if not self.report: self.summary.setPlainText('No results yet.'); self.draw(); return
        r=self.report; p=r['populations'][('full','time_cut')[self.population.currentIndex()]]; fmt=lambda x:'n/a' if x is None else f'{x:,.9g}' if isinstance(x,(int,float)) else str(x)
        lines=[f'{k}: {fmt(v)}' for k,v in p.items() if k not in ('maps','ports','gap_histogram')]; lines+=['','Port | Raw hits | Rate (Hz) | Mean busy (%) | Max busy (%) | Lost pixel-hit proxy | Eligible hit fraction']
        for q in p['ports']:
            pct=lambda k:None if q[k] is None else 100*q[k]
            lines.append(f'{q["layout"]} P{q["port"]} | {q["hits"]:,} | {fmt(q["raw_hit_rate_hz"])} | {fmt(pct("mean_busy_fraction"))} | {fmt(pct("max_pixel_busy_fraction"))} | {fmt(q["estimated_lost_pixel_hits"])} | {fmt(q["model_coverage_fraction"])}')
        lines+=['','Acquisition audit:']
        for a in r['acquisitions']: lines.append(f'{a["filename"]}: {a["raw_records"]:,} raw records; {a["outside_configured_exposure"]:,} outside exposure; warnings: {a["timing_warnings"]}')
        self.summary.setPlainText('\n'.join(lines+['',*r['notes']])); self.draw()
    def draw(self,*_):
        self.fig.clear(); ax=self.fig.add_subplot(111); k=self.kind.currentIndex(); p=None if self.report is None else self.report['populations'][('full','time_cut')[self.population.currentIndex()]]; xlabel='Detector x (pixel)'; ylabel='Detector y (pixel)'
        if p is None: ax.text(.5,.5,'Calculate diagnostics to display results.',ha='center',va='center',transform=ax.transAxes); ax.set_axis_off()
        elif k==0:
            ax.stairs(p['gap_histogram'],self.report['gap_edges_ns']); xlabel='Time since previous hit on same pixel (ns)'; ylabel='Count'; ax.set_yscale('log' if self.log.isChecked() else 'linear'); ax.grid(alpha=.2)
        else:
            key=('hits','rate_hz','busy_fraction','busy_overlap_hits','estimated_lost_pixel_hits','model_eligible_pixel_seconds')[k-1]; val=p['maps'][key]
            if val is None: ax.text(.5,.5,'Unavailable: no configured exposure.',ha='center',va='center',transform=ax.transAxes)
            else:
                a=np.asarray(val); a=a*100 if key=='busy_fraction' else a
                if key=='estimated_lost_pixel_hits': a=np.ma.masked_where(np.asarray(p['maps']['model_eligible_pixel_seconds'])<=0,a)
                positive=np.ma.asarray(a).compressed(); positive=positive[positive>0]; norm=LogNorm(vmin=positive.min(),vmax=max(positive.max(),positive.min()*1.001)) if self.log.isChecked() and positive.size else None; im=ax.imshow(np.ma.masked_less_equal(a,0) if norm else a,origin='lower',interpolation='nearest',norm=norm); ax.axvline(255.5,color='white',linestyle=':',linewidth=.8); self.fig.colorbar(im,ax=ax,label='%' if key=='busy_fraction' else self.kind.currentText())
        ax.set(title=self.labels.get(k,(self.kind.currentText(),xlabel,ylabel))[0],xlabel=self.labels.get(k,('',xlabel,ylabel))[1],ylabel=self.labels.get(k,('',xlabel,ylabel))[2]); self.canvas.draw_idle()
    def edit_labels(self):
        k=self.kind.currentIndex(); ax=self.fig.axes[0]; d=QDialog(self); f=QFormLayout(d); es=[QLineEdit(s) for s in (ax.get_title(),ax.get_xlabel(),ax.get_ylabel())]
        for label,w in zip(('Title','x label','y label'),es): f.addRow(label,w)
        b=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel); b.accepted.connect(d.accept); b.rejected.connect(d.reject); f.addRow(b)
        if d.exec(): self.labels[k]=tuple(w.text() for w in es); self.draw()
    def export(self):
        if not self.report:return
        path,_=QFileDialog.getSaveFileName(self,'Save dead-time report','dead_time_diagnostics.json','JSON (*.json)')
        if path:
            try:save_report(path,self.report)
            except Exception as exc: QMessageBox.warning(self,'Save report',str(exc))
