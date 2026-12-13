"""Phase 7 UI: centered aperture sensitivity without modifying production ROIs."""
from pathlib import Path
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.patches import Rectangle
from PyQt6.QtWidgets import (QWidget,QVBoxLayout,QHBoxLayout,QFormLayout,QLabel,QComboBox,QLineEdit,QCheckBox,
    QPushButton,QPlainTextEdit,QTabWidget,QFileDialog,QMessageBox,QDialog,QDialogButtonBox)
from analysis.roi_size_sensitivity import ROISizeConfig,roi_size_report,save_report,SCOPES

class ROISizePanel(QWidget):
    def __init__(self,runner,parent=None):
        super().__init__(parent); self.runner=runner; self.data=None; self.context=None; self.rois=None; self.report=None; self.busy=False; self.labels={}
        v=QVBoxLayout(self); self.status=QLabel(); self.status.setWordWrap(True); v.addWidget(self.status)
        row=QHBoxLayout(); self.acq=QComboBox(); self.acq.addItem('All acquisitions',None); row.addWidget(self.acq)
        self.layout_choice=QComboBox(); self.layout_choice.addItems(('Object-out ROI layout','Object-in ROI layout')); row.addWidget(self.layout_choice); v.addLayout(row)
        row=QHBoxLayout(); row.addWidget(QLabel('Ports in union:')); self.ports=[]
        for i in range(6):
            cb=QCheckBox(f'P{i+1}'); self.ports.append(cb); row.addWidget(cb); cb.toggled.connect(self.invalidate)
        row.addStretch(); v.addLayout(row)
        f=QFormLayout(); self.fields={}
        for key,label,val in [('sizes','Centered square sides (pixels)','2,4,6'),('margins_keV','Candidate energy margins (keV)','0,0.1,0.5,1'),('integration_windows_ns','Integration windows (ns)','10.4,20,50,100,200'),('phase','Occupancy phase [0,1)','0'),('energy_bin_keV','Spectrum bin (keV)','1'),('energy_plot_max_keV','Spectrum max (keV)','80')]:
            w=QLineEdit(val); self.fields[key]=w; f.addRow(label,w); w.textChanged.connect(self.invalidate)
        v.addLayout(f)
        row=QHBoxLayout(); self.run=QPushButton('Run centered ROI sweep…'); self.run.clicked.connect(self.calculate); row.addWidget(self.run)
        self.save=QPushButton('Save aggregate JSON…'); self.save.clicked.connect(self.export); row.addWidget(self.save)
        self.edit=QPushButton('Edit plot labels…'); self.edit.clicked.connect(self.edit_labels); row.addWidget(self.edit); v.addLayout(row)
        row=QHBoxLayout(); self.population=QComboBox(); self.population.addItems(('All reconstructed clusters','Current export selection')); self.population.setCurrentIndex(1); row.addWidget(self.population)
        self.kind=QComboBox(); self.kind.addItems(('Photon count','Relative photon count','Boundary ambiguity (%)','Count sensitivity interval','Detected rate (Hz)','Energy spectra','Occupancy vs aperture size','Occupancy vs integration window','ROI layout')); row.addWidget(self.kind); v.addLayout(row)
        row=QHBoxLayout(); self.scope=QComboBox(); self.scope.addItems((*SCOPES[:-1],'Selected port union')); self.scope.setCurrentIndex(6); row.addWidget(self.scope)
        row.addWidget(QLabel('Margin')); self.margin=QComboBox(); row.addWidget(self.margin); row.addWidget(QLabel('Window')); self.width=QComboBox(); row.addWidget(self.width); self.log=QCheckBox('Log y'); row.addWidget(self.log); v.addLayout(row)
        self.tabs=QTabWidget(); v.addWidget(self.tabs,1); page=QWidget(); pv=QVBoxLayout(page); self.fig=Figure(figsize=(9,5),constrained_layout=True); self.canvas=FigureCanvasQTAgg(self.fig); pv.addWidget(NavigationToolbar2QT(self.canvas,page)); pv.addWidget(self.canvas,1); self.tabs.addTab(page,'Plots')
        self.summary=QPlainTextEdit(); self.summary.setReadOnly(True); self.tabs.addTab(self.summary,'Counts and occupancy')
        guide=QPlainTextEdit(); guide.setReadOnly(True); guide.setPlainText('Phase 7 compares even-sided squares centered exactly on the selected nominal 4 × 4 ROIs. The nominal size is always included. No clipping, overlap or crossing of the original chip is allowed. The chosen object-in/out layout is analyzed independently. All defined ports are reported, and the checked ports define the union (no double counting).\n\nThis test reruns the unchanged nominal reconstruction with the existing boundary observer for each size and acquisition. All nine event arrays must agree. Original data and calibration must remain available. The HDF5 export is not modified. Start with one acquisition to assess cost.\n\nBoundary ambiguity and count intervals are per port, not the union. Ambiguity percentages use usable clusters touching that port as denominator. Unusable energies are held fixed in count intervals. Rates count events within known half-open active exposure. Occupancy uses nominal membership and complete nonoverlapping bins per acquisition. Missing exposure is omitted from rates and occupancy; count/spectrum populations remain available. All includes invalid-energy clusters in counts; spectra require valid energy. Export uses current preview cuts.\n\nChanging aperture size selects a different physical population and may change signal flux or background. This sensitivity test is not proof of localization accuracy or photon-number resolution.'); self.tabs.addTab(guide,'Guide')
        self.acq.currentIndexChanged.connect(self.invalidate); self.layout_choice.currentIndexChanged.connect(self.layout_changed)
        for w in (self.population,self.kind,self.scope,self.margin,self.width): w.currentIndexChanged.connect(self.render)
        self.log.toggled.connect(self.draw); self.layout_changed()
    def set_data(self,data):
        self.data=data; self.context=None; self.acq.blockSignals(True); self.acq.clear(); self.acq.addItem('All acquisitions',None)
        if data is not None:
            for i,p in enumerate(data.t3p_files): self.acq.addItem(Path(p).name,i)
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
        self.refresh()
    def refresh(self):
        ready=self.data is not None and self.context is not None and self.rois is not None
        self.run.setEnabled(ready and not self.busy); self.save.setEnabled(self.report is not None and not self.busy); self.edit.setEnabled(self.report is not None)
        msg='Load port ROIs, reconstruct photons and update preview cuts first.'
        if ready:
            c=self.context; msg=f'Fixed reconstruction {self.data.charge_window_ns:g} ns / {self.data.maximum_span_ns:g} ns. Export cuts {c["start_s"]:.12g}–{c["end_s"]:.12g} s; {c["energy_min_keV"]:g}–{c["energy_max_keV"]:g} keV. Reruns raw reconstruction for each size; no production change.'
        self.status.setText(msg)
    def invalidate(self,*_): self.report=None; self.render(); self.refresh()
    def calculate(self):
        if self.busy or self.data is None or self.context is None or self.rois is None:return
        try:
            vals={k:(tuple(int(v.strip()) for v in w.text().split(',')) if k=='sizes' else tuple(float(v.strip()) for v in w.text().split(',')) if k in ('margins_keV','integration_windows_ns') else float(w.text())) for k,w in self.fields.items()}
            cfg=ROISizeConfig(**self.context,**vals,layout=self.layout_choice.currentIndex(),ports=tuple(i+1 for i,w in enumerate(self.ports) if w.isChecked()))
            data=self.data; rois=self.rois; sizes,*_=cfg.validate(rois); a=self.acq.currentData(); ids=None if a is None else (a,)
        except Exception as exc: QMessageBox.warning(self,'ROI sensitivity',str(exc)); return
        if QMessageBox.question(self,'Run ROI sweep?',f'This performs {len(sizes)} nominal reconstructions per selected acquisition, with different diagnostic ROIs. The original dataset remains in memory. Substantial CPU time and RAM may be required. Continue?',QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No,QMessageBox.StandardButton.No)!=QMessageBox.StandardButton.Yes: return
        self.invalidate(); self.runner(lambda progress:roi_size_report(data,cfg,rois,ids,progress),self.finished,'Running centered ROI sensitivity…')
    def finished(self,r):
        self.report=r
        for w,values in ((self.margin,r['margins_keV']),(self.width,r['integration_windows_ns'])):
            w.blockSignals(True); w.clear()
            for x in values:w.addItem(f'{x:g}',x)
            w.blockSignals(False)
        self.render(); self.refresh()
    def render(self,*_):
        r=self.report; lines=['No ROI sensitivity results yet.']; fmt=lambda x:'n/a' if x is None else f'{x:,.9g}'
        if r:
            name=('all','export')[self.population.currentIndex()]; eps=self.margin.currentData(); w=self.width.currentData()
            lines=[f'Source layout {r["layout"]}; selected union {r["settings"]["ports"]}; population {name}. All nominal reruns verified.','']
            for q in r['results']:
                p=q['populations'][name]; lines.append(f'{q["size"]} × {q["size"]} | exposure {p["exposure_s"]:.12g} s from {p["exposure_acquisitions"]}/{len(r["acquisitions"])} acquisitions')
                for label,s in p['scopes'].items():
                    if s is None:continue
                    lines.append(f'  {label}: {s["count"]:,} events; relative {fmt(s["relative_count_percent"])}%; rate {fmt(s["rate_hz"])} Hz; valid {s["valid_energy"]:,}')
                    amb=next((a for a in s['boundary_ambiguity'] or [] if a['margin_keV']==eps),None)
                    if amb:lines.append(f'    margin {eps:g} keV: exact {amb["exact_boundary_ties"]:,}; ambiguities {amb["boundary_ambiguities"]:,}; usable touching {amb["usable_touching"]:,}; fraction {fmt(amb["ambiguity_percent_of_usable_touching"])}%; interval [{amb["min_count"]:,}, {amb["max_count"]:,}]; unusable touching {amb["unusable_touching"]:,}')
                    o=next((a for a in s['occupancy'] or [] if a['window_ns']==w),None)
                    if o:lines.append(f'    {w:g} ns: W0/1/2/3+ {o["empty"]:,}/{o["single"]:,}/{o["double"]:,}/{o["three_or_more"]:,}; P1|nonempty {fmt(None if o["p1_given_nonempty"] is None else 100*o["p1_given_nonempty"])}%')
                lines.append('')
            lines+=r['notes']
        self.summary.setPlainText('\n'.join(lines)); self.draw()
    def draw(self,*_):
        self.fig.clear(); ax=self.fig.add_subplot(111); r=self.report
        if not r: ax.text(.5,.5,'Run an ROI size sweep to display results.',ha='center',va='center',transform=ax.transAxes); ax.set_axis_off(); self.canvas.draw_idle(); return
        k=self.kind.currentIndex(); name=('all','export')[self.population.currentIndex()]; label=SCOPES[self.scope.currentIndex()]; sizes=[q['size'] for q in r['results']]; rows=[q['populations'][name]['scopes'][label] for q in r['results']]; xlabel='Square aperture side (pixels)'; ylabel='Count'; eps=self.margin.currentData(); w=self.width.currentData(); num=lambda x:np.nan if x is None else x
        amb=[next((a for a in (s['boundary_ambiguity'] or []) if a['margin_keV']==eps),None) if s else None for s in rows]
        if k==8:
            xlabel='Detector x (pixel)'; ylabel='Detector y (pixel)'; ax.set_xlim(-.5,511.5); ax.set_ylim(-.5,255.5); ax.set_aspect('equal'); ax.axvline(255.5,color='gray',ls=':')
            for q in r['results']:
                for j,b in enumerate(q['bounds']):
                    if b is None:continue
                    a,c,d,e=b; patch=Rectangle((a-.5,d-.5),c-a,e-d,fill=False,ls='-' if q['is_nominal'] else '--',edgecolor=f'C{sizes.index(q["size"])%10}',label=f'{q["size"]} × {q["size"]}' if j==next(i for i,b in enumerate(q['bounds']) if b is not None) else None); ax.add_patch(patch)
                    if q['is_nominal']:ax.text((a+c-1)/2,e+4,f'P{j+1}',ha='center',fontsize=8)
        elif all(s is None for s in rows): ax.text(.5,.5,'Port not defined in this layout.',ha='center',transform=ax.transAxes)
        elif k in (2,3) and label=='union': ax.text(.5,.5,'Choose an individual port for boundary diagnostics.',ha='center',transform=ax.transAxes)
        elif k in (0,1,4):
            field={0:'count',1:'relative_count_percent',4:'rate_hz'}[k]; ylabel={0:'Photon-event count',1:'Count relative to 4 × 4 (%)',4:'Detected event rate (Hz)'}[k]; ax.plot(sizes,[num(s[field]) if s else np.nan for s in rows],'o-')
        elif k==2: ylabel='Ambiguities / usable touching (%)'; ax.plot(sizes,[num(a['ambiguity_percent_of_usable_touching']) if a else np.nan for a in amb],'o-')
        elif k==3:
            ylabel='Photon-event count'; ax.plot(sizes,[s['count'] if s else np.nan for s in rows],'o-',label='Nominal localization'); ax.fill_between(sizes,[a['min_count'] if a else np.nan for a in amb],[a['max_count'] if a else np.nan for a in amb],alpha=.22,label='Candidate membership interval')
        elif k==5:
            xlabel='Energy (keV)'; ylabel='Valid-energy event count'
            for n,s in zip(sizes,rows):
                if s:ax.stairs(s['spectrum'],r['energy_edges_keV'],label=f'{n} × {n}')
        elif k==6:
            ylabel='P(N=1 | N≥1) (%)'; ax.plot(sizes,[100*num(next((o['p1_given_nonempty'] for o in s['occupancy'] or [] if o['window_ns']==w),None)) if s else np.nan for s in rows],'o-')
        elif k==7:
            xlabel='Integration window (ns)'; ylabel='P(N=1 | N≥1) (%)'
            for n,s in zip(sizes,rows):
                if s and s['occupancy']:ax.plot([o['window_ns'] for o in s['occupancy']],[100*num(o['p1_given_nonempty']) for o in s['occupancy']],'o-',label=f'{n} × {n}')
        if k not in (5,7,8): ax.axvline(4,color='gray',ls=':',label='Nominal size'); ax.set_xticks(sizes)
        if ax.get_legend_handles_labels()[0]: ax.legend(fontsize=8)
        if self.log.isChecked() and k!=8:ax.set_yscale('log',nonpositive='mask')
        ax.set(title=self.labels.get(k,(self.kind.currentText()+' — '+label,xlabel,ylabel))[0],xlabel=self.labels.get(k,('',xlabel,ylabel))[1],ylabel=self.labels.get(k,('',xlabel,ylabel))[2]); ax.grid(alpha=.2); self.canvas.draw_idle()
    def edit_labels(self):
        k=self.kind.currentIndex(); ax=self.fig.axes[0]; d=QDialog(self); f=QFormLayout(d); es=[QLineEdit(v) for v in (ax.get_title(),ax.get_xlabel(),ax.get_ylabel())]
        for label,w in zip(('Title','x label','y label'),es):f.addRow(label,w)
        b=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel); b.accepted.connect(d.accept); b.rejected.connect(d.reject); f.addRow(b)
        if d.exec():self.labels[k]=tuple(w.text() for w in es); self.draw()
    def export(self):
        if not self.report:return
        path,_=QFileDialog.getSaveFileName(self,'Save aggregate report','roi_size_sensitivity.json','JSON (*.json)')
        if path:
            try:save_report(path,self.report)
            except Exception as exc:QMessageBox.warning(self,'Save report',str(exc))
