"""Phase 5 window-sweep controls; no production data modifications."""
from pathlib import Path
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from PyQt6.QtWidgets import (QWidget,QVBoxLayout,QHBoxLayout,QFormLayout,QLabel,QComboBox,QLineEdit,QCheckBox,
    QPushButton,QPlainTextEdit,QTabWidget,QFileDialog,QMessageBox,QDialog,QDialogButtonBox)
from analysis.window_sensitivity import SweepConfig,sweep_report,save_report,GROUPS

class WindowSweepPanel(QWidget):
    def __init__(self,runner,parent=None):
        super().__init__(parent); self.runner=runner; self.data=None; self.context=None; self.rois=None; self.report=None; self.busy=False; self.labels={}
        v=QVBoxLayout(self); self.status=QLabel(); self.status.setWordWrap(True); v.addWidget(self.status)
        row=QHBoxLayout(); self.acq=QComboBox(); self.acq.addItem('All acquisitions',None); row.addWidget(self.acq)
        self.layout_choice=QComboBox(); self.layout_choice.addItems(('Object-out ROI layout','Object-in ROI layout')); row.addWidget(self.layout_choice); v.addLayout(row)
        row=QHBoxLayout(); self.ports=[]
        for i in range(6):
            cb=QCheckBox(f'P{i+1}'); self.ports.append(cb); row.addWidget(cb); cb.toggled.connect(self.invalidate)
        row.addStretch(); v.addLayout(row)
        f=QFormLayout(); self.fields={}
        for key,label,val in [('link_windows_ns','Charge-sharing windows (ns)','100,150,170,190,210,230'),('integration_windows_ns','Occupancy integration windows (ns)','10.4,20,50,100,200'),('phase','Occupancy phase [0,1)','0'),('high_energy_keV','High energy ≥ (keV)','39.75'),('energy_bin_keV','Spectrum bin (keV)','1'),('energy_plot_max_keV','Spectrum max (keV)','80')]:
            w=QLineEdit(val); self.fields[key]=w; f.addRow(label,w); w.textChanged.connect(self.invalidate)
        v.addLayout(f)
        row=QHBoxLayout(); self.run=QPushButton('Run reconstruction window sweep…'); self.run.clicked.connect(self.calculate); row.addWidget(self.run)
        self.save=QPushButton('Save aggregate JSON…'); self.save.clicked.connect(self.export); row.addWidget(self.save)
        b=QPushButton('Edit plot labels…'); b.clicked.connect(self.edit_labels); row.addWidget(b); v.addLayout(row)
        row=QHBoxLayout(); self.population=QComboBox(); self.population.addItems(('All reconstructed clusters','Current export selection')); row.addWidget(self.population)
        self.kind=QComboBox(); self.kind.addItems(('Relative photon count','Cluster-size distribution','Energy spectra','High-energy fraction','Port photon counts','Conditional occupancy vs link window','Conditional occupancy vs integration window')); row.addWidget(self.kind)
        self.scope=QComboBox(); self.scope.addItems(('Detector','Selected port union')); row.addWidget(self.scope)
        self.width=QComboBox(); row.addWidget(self.width); self.log=QCheckBox('Log y'); row.addWidget(self.log); v.addLayout(row)
        row=QHBoxLayout(); self.curves=[]
        for g in GROUPS:
            cb=QCheckBox(g+' hits'); cb.setChecked(True); self.curves.append(cb); row.addWidget(cb); cb.toggled.connect(self.draw)
        row.addStretch(); v.addLayout(row)
        self.tabs=QTabWidget(); v.addWidget(self.tabs,1); page=QWidget(); pv=QVBoxLayout(page); self.fig=Figure(figsize=(9,5),constrained_layout=True); self.canvas=FigureCanvasQTAgg(self.fig); pv.addWidget(NavigationToolbar2QT(self.canvas,page)); pv.addWidget(self.canvas,1); self.tabs.addTab(page,'Plots')
        self.summary=QPlainTextEdit(); self.summary.setReadOnly(True); self.tabs.addTab(self.summary,'Counts and occupancy')
        guide=QPlainTextEdit(); guide.setReadOnly(True); guide.setPlainText('Phase 5 is an optional expensive test. Each raw acquisition is reread once; the existing calibration and clustering wrapper is executed for each requested link window (nominal always included), with maximum span fixed. Alternative clusters are discarded after aggregation. No HDF5 files are written. Nominal reruns must match all nine production arrays. The original raw acquisition files and calibration XML must remain accessible.\n\nAll counts include clusters with failed energies; spectra and high-energy populations require valid energy. Export counts use the captured preview cuts exactly. High-energy flags are not proof of merging. Occupancy uses full, nonoverlapping half-open bins separately per acquisition; unknown configured exposure is omitted only from occupancy. Layouts are alternatives; select a union of defined ports for occupancy. Counts include partial-bin events; occupancy does not.\n\nA plateau is evidence of robustness to this sweep, not proof of correct reconstruction. Short windows may split clusters and long windows may merge independent events; the fixed span can constrain both. No automatic window selection or change to nominal output.'); self.tabs.addTab(guide,'Guide')
        self.acq.currentIndexChanged.connect(self.invalidate); self.layout_choice.currentIndexChanged.connect(self.layout_changed)
        for w in (self.population,self.kind,self.scope,self.width): w.currentIndexChanged.connect(self.draw)
        self.log.toggled.connect(self.draw); self.layout_changed()
    def set_data(self,data):
        self.data=data; self.context=None; self.acq.blockSignals(True); self.acq.clear(); self.acq.addItem('All acquisitions',None)
        if data is not None:
            for i,p in enumerate(data.t3p_files): self.acq.addItem(Path(p).name,i)
            nominal=data.charge_window_ns; span=data.maximum_span_ns
            ws=sorted({w for w in (100,150,170,190,210,230,nominal) if w<=span})
            self.fields['link_windows_ns'].setText(', '.join(f'{w:g}' for w in ws))
        self.acq.blockSignals(False); self.invalidate()
    def set_pending_rois(self,rois): self.rois=rois; self.layout_changed()
    def layout_changed(self,*_):
        for i,w in enumerate(self.ports):
            defined=self.rois is not None and self.rois.sets[self.layout_choice.currentIndex()][i] is not None
            w.blockSignals(True); w.setChecked(defined); w.setEnabled(defined and not self.busy); w.blockSignals(False)
        self.invalidate()
    def update_selection(self,context):
        c=None if context is None else {k:context[k] for k in ('start_s','end_s','energy_min_keV','energy_max_keV')}
        if c!=self.context: self.context=c; self.invalidate()
    def set_busy(self,busy):
        self.busy=busy
        for w in (*self.fields.values(),self.acq,self.layout_choice): w.setEnabled(not busy)
        for i,w in enumerate(self.ports): w.setEnabled(not busy and self.rois is not None and self.rois.sets[self.layout_choice.currentIndex()][i] is not None)
        self.refresh_status()
    def invalidate(self,*_): self.report=None; self.render(); self.refresh_status()
    def refresh_status(self):
        ready=self.data is not None and self.context is not None
        self.run.setEnabled(ready and not self.busy); self.save.setEnabled(self.report is not None and not self.busy)
        msg='Reconstruct photons and update preview cuts before starting the sweep.'
        if ready:
            c=self.context; msg=f'Nominal {self.data.charge_window_ns:g} ns; fixed maximum span {self.data.maximum_span_ns:g} ns. Export cuts {c["start_s"]:.12g}–{c["end_s"]:.12g} s, {c["energy_min_keV"]:g}–{c["energy_max_keV"]:g} keV. Rereads original T3P files; can be expensive.'
        if ready and self.rois is None: msg+=' No ROI selected: whole-detector analysis only.'
        self.status.setText(msg)
    def calculate(self):
        if self.busy or self.data is None or self.context is None:return
        try:
            vals={k:tuple(float(v.strip()) for v in w.text().split(',')) if k.endswith('windows_ns') else float(w.text()) for k,w in self.fields.items()}
            cfg=SweepConfig(**self.context,**vals,layout=self.layout_choice.currentIndex(),ports=tuple(i+1 for i,w in enumerate(self.ports) if w.isChecked()))
            data=self.data; rois=self.rois; cfg.validate(data.charge_window_ns,data.maximum_span_ns,rois); a=self.acq.currentData(); ids=None if a is None else (a,)
        except Exception as exc: QMessageBox.warning(self,'Window sweep',str(exc)); return
        n=len(set(cfg.link_windows_ns)|{float(data.charge_window_ns)})
        if QMessageBox.question(self,'Run full window sweep?',f'This performs {n} complete reconstructions per selected acquisition, including the nominal window. The original dataset remains in memory. This can require substantial CPU time and RAM. Continue?',QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No,QMessageBox.StandardButton.No)!=QMessageBox.StandardButton.Yes: return
        self.invalidate(); self.runner(lambda progress:sweep_report(data,cfg,rois,ids,progress),self.finished,'Running reconstruction window sweep…')
    def finished(self,r):
        self.report=r; self.width.blockSignals(True); self.width.clear()
        for w in r['results'][0]['populations']['all']['occupancy']['detector'] or [{'window_ns':w} for w in sorted(set(r['settings']['integration_windows_ns']))]: self.width.addItem(f'{w["window_ns"]:g} ns',w['window_ns'])
        self.width.blockSignals(False); self.render(); self.refresh_status()
    def render(self):
        r=self.report; lines=['No sweep results yet.']
        if r:
            lines=[f'Nominal {r["nominal_window_ns"]:g} ns; fixed span {r["maximum_span_ns"]:g} ns. All nominal comparisons passed.','']
            for w in r['results']:
                lines.append(f'Link window {w["link_window_ns"]:g} ns | span-rejected links {w["span_rejected_links"]:,} | occupancy acquisitions {w["occupancy_acquisitions"]}/{len(r["acquisitions"])}')
                for name,p in w['populations'].items():
                    pct=p['relative_count_percent']; lines.append(f'  {name}: {p["clusters"]:,} clusters, relative '+('n/a' if pct is None else f'{pct:.8f}%')+f'; valid {p["valid_energy"]:,}; high {p["high_energy"]:,}; sizes {p["sizes"]}')
                    if p['ports'] is not None: lines.append(f'    ports {p["ports"]}; union {p["union_count"]:,}')
                    for scope,rows in p['occupancy'].items():
                        if rows is None: lines.append(f'    {scope}: occupancy unavailable'); continue
                        for o in rows:
                            v=o['p1_given_nonempty']; lines.append(f'    {scope}, {o["window_ns"]:g} ns: N0/1/2/3+ = {o["empty"]:,}/{o["single"]:,}/{o["double"]:,}/{o["three_or_more"]:,}; photons {o["photons"]:,}; P1|≥1 '+('n/a' if v is None else f'{100*v:.8f}%'))
                lines.append('')
            lines+=r['notes']
        self.summary.setPlainText('\n'.join(lines)); self.draw()
    def draw(self,*_):
        self.fig.clear(); ax=self.fig.add_subplot(111); r=self.report
        if not r: ax.text(.5,.5,'Run a sweep to display results.',ha='center',va='center',transform=ax.transAxes); ax.set_axis_off(); self.canvas.draw_idle(); return
        ws=[q['link_window_ns'] for q in r['results']]; p=[q['populations'][('all','export')[self.population.currentIndex()]] for q in r['results']]; k=self.kind.currentIndex(); xlabel='Charge-sharing window (ns)'; ylabel='Counts'; scope=('detector','port_union')[self.scope.currentIndex()]
        num=lambda x:np.nan if x is None else x
        if k==0: ax.plot(ws,[num(q['relative_count_percent']) for q in p],'o-'); ylabel='Count relative to nominal (%)'
        elif k==1:
            for j,cb in enumerate(self.curves):
                if cb.isChecked(): ax.plot(ws,[q['sizes'][j] for q in p],'o-',label=GROUPS[j]+' hits')
        elif k==2:
            xlabel='Energy (keV)'; edges=r['energy_edges_keV']; chosen=[j for j,c in enumerate(self.curves) if c.isChecked()]
            for w,q in zip(ws,p): ax.stairs(np.asarray(q['spectrum_by_size'])[chosen].sum(axis=0),edges,label=f'{w:g} ns')
        elif k==3: ax.plot(ws,[100*num(q['high_fraction']) for q in p],'o-'); ylabel='High-energy fraction of valid (%)'
        elif k==4:
            if r['roi'] is not None:
                layout=('out','in')[r['settings']['layout']]
                for j,b in enumerate(r['roi']['rois'][layout]):
                    if b is not None: ax.plot(ws,[q['ports'][layout][j] for q in p],'o-',label=f'P{j+1}')
        elif k==5:
            width=self.width.currentData(); ylabel='P(N=1 | N≥1) (%)'
            vals=[next((o['p1_given_nonempty'] for o in q['occupancy'].get(scope) or [] if o['window_ns']==width),None) for q in p]
            ax.plot(ws,[100*num(v) for v in vals],'o-')
        else:
            xlabel='Integration window (ns)'; ylabel='P(N=1 | N≥1) (%)'
            for w,q in zip(ws,p):
                rows=q['occupancy'].get(scope) or []; ax.plot([o['window_ns'] for o in rows],[100*num(o['p1_given_nonempty']) for o in rows],'o-',label=f'{w:g} ns')
        if k not in (2,6): ax.axvline(r['nominal_window_ns'],color='gray',linestyle=':',label='Nominal')
        if ax.get_legend_handles_labels()[0]: ax.legend(fontsize=8)
        if self.log.isChecked():
            ax.set_yscale('log',nonpositive='mask')
        title,xlabel,ylabel=self.labels.get(k,(self.kind.currentText(),xlabel,ylabel)); ax.set(title=title,xlabel=xlabel,ylabel=ylabel); ax.grid(alpha=.2); self.canvas.draw_idle()
    def edit_labels(self):
        k=self.kind.currentIndex(); ax=self.fig.axes[0]; d=QDialog(self); f=QFormLayout(d); es=[QLineEdit(v) for v in (ax.get_title(),ax.get_xlabel(),ax.get_ylabel())]
        for label,w in zip(('Title','x label','y label'),es):f.addRow(label,w)
        b=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel); b.accepted.connect(d.accept); b.rejected.connect(d.reject); f.addRow(b)
        if d.exec():self.labels[k]=tuple(w.text() for w in es); self.draw()
    def export(self):
        if not self.report:return
        path,_=QFileDialog.getSaveFileName(self,'Save aggregate report','charge_window_sensitivity.json','JSON (*.json)')
        if path:
            try:save_report(path,self.report)
            except Exception as exc:QMessageBox.warning(self,'Save report',str(exc))
