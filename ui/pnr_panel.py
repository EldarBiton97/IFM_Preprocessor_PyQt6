"""Phase 4 read-only PNR quality assurance; calculations in normal worker."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from PyQt6.QtWidgets import (QWidget,QVBoxLayout,QHBoxLayout,QLabel,QComboBox,QLineEdit,QCheckBox,
    QPushButton,QPlainTextEdit,QTabWidget,QFormLayout,QFileDialog,QMessageBox,QDialog,QDialogButtonBox)
from analysis.pnr_diagnostics import PNRConfig, pnr_report, save_report, POPULATIONS, GROUPS

class PNRPanel(QWidget):
    def __init__(self,runner,parent=None):
        super().__init__(parent); self.runner=runner; self.data=None; self.report=None; self.context=None; self.rois=None; self.busy=False
        self.plot_labels={}; v=QVBoxLayout(self)
        self.status=QLabel(); self.status.setWordWrap(True); v.addWidget(self.status)
        row=QHBoxLayout(); self.acq=QComboBox(); self.acq.addItem('All acquisitions',None); row.addWidget(self.acq)
        self.population=QComboBox(); self.population.addItems(POPULATIONS); row.addWidget(self.population); v.addLayout(row)
        form=QFormLayout(); self.fields={}
        for key,label,val in [('high_energy_keV','High energy ≥ (keV)','39.75'),('energy_bin_keV','Energy bin (keV)','1'),('energy_max_plot_keV','Energy plot max (keV)','80'),('span_bin_ns','Span bin (ns)','5'),('span_max_plot_ns','Span plot max (ns)','250'),('coincidence_window_ns','Forward coincidence model window (ns)','190')]:
            w=QLineEdit(val); self.fields[key]=w; form.addRow(label,w); w.textChanged.connect(self.invalidate)
        v.addLayout(form)
        row=QHBoxLayout(); self.run=QPushButton('Calculate merging diagnostics'); self.run.clicked.connect(self.calculate); row.addWidget(self.run)
        self.save=QPushButton('Save diagnostics JSON…'); self.save.clicked.connect(self.export); row.addWidget(self.save)
        self.labels=QPushButton('Edit plot labels…'); self.labels.clicked.connect(self.edit_labels); row.addWidget(self.labels); v.addLayout(row)
        row=QHBoxLayout(); self.kind=QComboBox(); self.kind.addItems(('Energy by cluster size','Energy vs temporal span','Detected event rate map','High-energy cluster map','Expected forward pairs map')); row.addWidget(self.kind)
        self.log=QCheckBox('Log counts / color scale'); self.log.setChecked(True); row.addWidget(self.log); v.addLayout(row)
        row=QHBoxLayout(); self.curves=[]
        for g in GROUPS:
            cb=QCheckBox(g); cb.setChecked(True); self.curves.append(cb); row.addWidget(cb); cb.toggled.connect(self.draw)
        row.addStretch(); v.addLayout(row)
        self.tabs=QTabWidget(); v.addWidget(self.tabs,1)
        page=QWidget(); pv=QVBoxLayout(page); self.fig=Figure(figsize=(9,5),constrained_layout=True); self.canvas=FigureCanvasQTAgg(self.fig); pv.addWidget(NavigationToolbar2QT(self.canvas,page)); pv.addWidget(self.canvas,1); self.tabs.addTab(page,'Plots')
        self.summary=QPlainTextEdit(); self.summary.setReadOnly(True); self.tabs.addTab(self.summary,'Counts / model / ports')
        self.guide=QPlainTextEdit(); self.guide.setReadOnly(True); self.tabs.addTab(self.guide,'Guide')
        self.guide.setPlainText('Phase 4: no photon is changed, split, merged or rejected. High energy and long spans are warning signs only. The default 39.75 keV is 1.5 × 26.5 keV, not a validated multi-photon discriminator. Choose another threshold for a different beam.\n\nAll reconstructed clusters and the last preview/export selection are reported separately. Energy histograms exclude unresolved calibration failures; all-cluster rate includes nominal clusters even if energy failed. Repeated-hit counts reuse Phase 1 capture; selected repeat counts require matching cuts.\n\nLocal rate is reconstructed events per physical representative pixel divided by configured active exposure. Independent acquisition estimates are added, never pair across acquisitions. The model assumes stationary independent Poisson arrivals with measured rates: expected forward neighbor pairs = T × window × sum(r_i × sum r_j), where j is one of 8 distinct same-chip neighbors. The event-weighted probability of ≥1 forward neighbor is sum(n_i × [1-exp(-window × sum r_j)])/sum(n_i). Neither estimates true lost photons; already merged and unrecorded photons, footprints, bunching, dead time and finite edge effects are not included. Port rows count initiating events by nominal ROI and include neighbors outside it. Rates exclude acquisitions without usable exposure metadata.\n\nChange preview cuts in main panel and update preview before recalculating. ROI layout definitions may be changed without reconstruction here; no port-boundary claims are made by this tab. JSON contains aggregate histograms and maps, not extra per-photon fields.')
        self.acq.currentIndexChanged.connect(self.invalidate); self.population.currentIndexChanged.connect(self.render); self.kind.currentIndexChanged.connect(self.draw); self.log.toggled.connect(self.draw)
        self.refresh_status(); self.render()
    def set_data(self,data):
        self.data=data; self.context=None; self.report=None
        self.acq.blockSignals(True); self.acq.clear(); self.acq.addItem('All acquisitions',None)
        if data is not None:
            for i,p in enumerate(data.t3p_files): self.acq.addItem(Path(p).name,i)
            self.fields['coincidence_window_ns'].setText(f'{data.charge_window_ns:g}')
            self.fields['span_max_plot_ns'].setText(f'{np.ceil(data.maximum_span_ns/5)*5:g}')
        self.acq.blockSignals(False); self.render(); self.refresh_status()
    def set_pending_rois(self,rois):
        self.rois=rois; self.invalidate()
    def update_selection(self,context):
        keys=('start_s','end_s','energy_min_keV','energy_max_keV')
        c=None if context is None else {k:context[k] for k in keys}
        if self.context!=c: self.context=c; self.invalidate()
        else: self.refresh_status()
    def set_busy(self,busy):
        self.busy=busy
        for w in (*self.fields.values(),self.acq): w.setEnabled(not busy)
        self.refresh_status()
    def invalidate(self,*_):
        self.report=None; self.render(); self.refresh_status()
    def refresh_status(self):
        ready=self.data is not None and self.context is not None
        self.run.setEnabled(ready and not self.busy); self.save.setEnabled(self.report is not None and not self.busy)
        msg='Reconstruct photons and update the preview selection to enable Phase 4.'
        if ready:
            c=self.context; msg=f'Current preview/export cuts: {c["start_s"]:.12g}–{c["end_s"]:.12g} s, {c["energy_min_keV"]:g}–{c["energy_max_keV"]:g} keV. All-cluster results also available.'
            msg+=' ROI file: '+(Path(self.rois.path).name if self.rois is not None else 'none selected (captured ROI fallback if available).')
        self.status.setText(msg)
    def calculate(self):
        if self.busy or self.data is None or self.context is None: return
        try:
            cfg=PNRConfig(**self.context,**{k:float(w.text()) for k,w in self.fields.items()}); cfg.validate()
            a=self.acq.currentData(); ids=None if a is None else (a,); data=self.data; rois=self.rois
        except Exception as exc: QMessageBox.warning(self,'PNR diagnostics',str(exc)); return
        self.invalidate()
        self.runner(lambda progress:pnr_report(data,cfg,ids,rois,progress),self.finished,'Calculating merging diagnostics…')
    def finished(self,report):
        self.report=report; self.render(); self.refresh_status()
    def render(self,*_):
        if self.report is None: self.summary.setPlainText('No results yet.'); self.draw(); return
        r=self.report; p=r['populations'][self.population.currentIndex()]; fmt=lambda x: 'n/a' if x is None else f'{x:.8g}'
        lines=[p['population'],f'High energy ≥ {r["settings"]["high_energy_keV"]:g} keV; model window {r["settings"]["coincidence_window_ns"]:g} ns', '', 'Cluster size | All | Valid energy | High energy | % of valid | E under/over | Span invalid/over']
        if self.population.currentIndex()==1 and r['settings']['energy_max_keV']<r['settings']['high_energy_keV']:
            lines.insert(2,'NOTE: export cut excludes all high-energy clusters by definition; inspect all-cluster results.')
        for g in p['groups']:
            lines.append(f'{g["group"]:7s} | {g["clusters"]:,} | {g["valid_energy"]:,} | {g["high_energy"]:,} | {fmt(None if g["high_fraction_of_valid"] is None else 100*g["high_fraction_of_valid"])} | {g["energy_underflow"]:,}/{g["energy_overflow"]:,} | {g["invalid_span"]:,}/{g["span_overflow"]:,}')
        lines+=['','Repeated physical-pixel hits:']
        if p['repeated_pixels'] is None: lines.append('Unavailable: enable Phase 1 capture with matching cuts.')
        else:
            for g in p['repeated_pixels']: lines.append(f'{g["group"]}: {g["repeated_pixel_clusters"]:,} clusters / {g["extra_repeated_hits"]:,} extra hits')
        lines+=['','Poisson forward-neighbor proxy model (not measured loss):',f'Modelled acquisitions: {p["model_acquisitions"]} (zero-based indices)']
        if p['model'] is None: lines.append('Unavailable: no valid configured exposure.')
        else: lines += [f'{k}: {fmt(v)}' for k,v in p['model'].items()]
        lines+=['','ROI | Assigned | Valid | High | Rate (Hz) | Expected forward pairs | Probability of forward neighbor']
        for q in p['ports']:
            m=q['model'] or {}; lines.append(f'{q["layout"]} P{q["port"]} | {q["clusters"]:,} | {q["valid_energy"]:,} | {q["high_energy"]:,} | {fmt(q["detected_rate_hz"])} | {fmt(m.get("expected_forward_neighbor_pairs"))} | {fmt(m.get("probability_forward_neighbor"))}')
        lines+=['','Acquisition exposure/model audit:']
        for a in r['acquisitions']:
            q=a['populations'][self.population.currentIndex()]; lines.append(f'{a["filename"]}: exposure {fmt(q["exposure_s"])} s; '+(q['model_omitted_reason'] or 'model included'))
        lines+=['','Limitations:',*r['warnings']]; self.summary.setPlainText('\n'.join(lines)); self.draw()
    def draw(self,*_):
        self.fig.clear(); ax=self.fig.add_subplot(111)
        if self.report is None: ax.text(.5,.5,'Calculate merging diagnostics',ha='center',va='center',transform=ax.transAxes); ax.set_axis_off(); self.canvas.draw_idle(); return
        r=self.report; p=r['populations'][self.population.currentIndex()]; k=self.kind.currentIndex(); ee=r['energy_edges_keV']; se=r['span_edges_ns']
        if k==0:
            for j,g in enumerate(GROUPS):
                if self.curves[j].isChecked(): ax.stairs(p['energy_by_size'][j],ee,label=g)
            ax.axvline(r['settings']['high_energy_keV'],ls='--',color='gray',label='High threshold'); ax.set_xlim(ee[0],ee[-1]); ax.set(xlabel='Cluster energy (keV)',ylabel='Clusters',title='Energy distribution by cluster size'); ax.legend()
            if self.log.isChecked() and np.any(p['energy_by_size']>0): ax.set_yscale('log')
        else:
            if k==1: m=p['energy_by_span']; extent=(ee[0],ee[-1],se[0],se[-1]); aspect='auto'; xlabel='Cluster energy (keV)'; ylabel='Cluster span (ns)'; title='Energy vs temporal span'; unit='Clusters'
            else:
                key,title,unit={2:('detected_rate_map','Reconstructed representative-pixel rate','Events/s'),3:('high_energy_map','High-energy clusters','Clusters'),4:('expected_pairs_map','Expected forward-neighbor pairs','Model pair count')}[k]; m=p[key]; extent=(-.5,511.5,-.5,255.5); aspect='equal'; xlabel='Detector x'; ylabel='Detector y'
            if m is None: ax.text(.5,.5,'No valid exposure for model',ha='center',va='center',transform=ax.transAxes)
            else:
                positive=m[m>0]; norm=LogNorm(vmin=float(positive.min()),vmax=max(float(positive.max()),float(positive.min())*1.001)) if self.log.isChecked() and len(positive) else None
                im=ax.imshow(np.ma.masked_less_equal(m,0) if norm else m,origin='lower',aspect=aspect,extent=extent,interpolation='nearest',norm=norm); self.fig.colorbar(im,ax=ax,label=unit)
            if k>=2: ax.axvline(255.5,ls='--',color='gray',lw=.7)
            ax.set(xlabel=xlabel,ylabel=ylabel,title=title)
        if k in self.plot_labels: ax.set(title=self.plot_labels[k][0],xlabel=self.plot_labels[k][1],ylabel=self.plot_labels[k][2])
        self.canvas.draw_idle()
    def edit_labels(self):
        if not self.fig.axes: return
        ax=self.fig.axes[0]; d=QDialog(self); d.setWindowTitle('Plot labels'); form=QFormLayout(d); fields=[]
        for label,val in [('Title',ax.get_title()),('X label',ax.get_xlabel()),('Y label',ax.get_ylabel())]:
            w=QLineEdit(val); form.addRow(label,w); fields.append(w)
        b=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel); b.accepted.connect(d.accept); b.rejected.connect(d.reject); form.addRow(b)
        if d.exec(): self.plot_labels[self.kind.currentIndex()]=tuple(w.text() for w in fields); self.draw()
    def export(self):
        if self.report is None or self.busy: return
        path,_=QFileDialog.getSaveFileName(self,'Save PNR diagnostics','pnr_merging_diagnostics.json','JSON (*.json)')
        if path:
            try: save_report(path,self.report)
            except Exception as exc: QMessageBox.warning(self,'PNR diagnostics',str(exc))
