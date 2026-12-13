"""Phase 2 port boundary validation viewer; read-only diagnostic aggregates."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.patches import Rectangle
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, QComboBox,
    QTabWidget, QPushButton, QPlainTextEdit, QFileDialog, QMessageBox, QTableWidget,
    QTableWidgetItem, QHeaderView, QDialog, QDialogButtonBox, QFormLayout, QLineEdit, QCheckBox)
from PyQt6.QtCore import Qt
from analysis.localization_diagnostics import GROUPS, POPULATIONS, ALL, USABLE
from analysis.port_diagnostics import SETS

HEADERS = ('Port', 'Pixels', 'Nominal inside', 'Touches ROI', 'Unusable touching',
           'Exact boundary ties', 'Inside → outside', 'Outside → inside', 'All ambiguous', '% usable touching', 'Strict count', 'Inclusive count', 'Potential decrease (%)', 'Potential increase (%)')
LABELS = (('Port boundary ambiguity by energy margin', 'Energy margin (keV)', 'Ambiguous clusters'),
          ('Detector ROI layout', 'Detector x (pixel)', 'Detector y (pixel)'))

class PortPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.data = self.audit = self.ports = None
        self.pending_rois = None
        self.context = None
        self.labels = [list(v) for v in LABELS]
        layout = QVBoxLayout(self)
        self.status = QLabel(); self.status.setWordWrap(True); layout.addWidget(self.status)
        row = QHBoxLayout()
        self.population = QComboBox(); self.population.addItems(POPULATIONS); self.population.setCurrentIndex(1)
        self.layout_choice = QComboBox(); self.layout_choice.addItems(('Object out ROI layout','Object in ROI layout'))
        self.group = QComboBox(); self.group.addItems(('All hit counts', *GROUPS))
        self.acquisition = QComboBox(); self.acquisition.addItem('All acquisitions')
        for w in (self.population,self.layout_choice,self.group,self.acquisition): row.addWidget(w)
        layout.addLayout(row)
        row = QHBoxLayout(); row.addWidget(QLabel('Energy margin (keV):'))
        self.threshold = QComboBox(); row.addWidget(self.threshold)
        self.log = QCheckBox('Log counts'); row.addWidget(self.log)
        self.fraction = QCheckBox('% usable touching'); row.addWidget(self.fraction)
        row.addStretch(1)
        self.settings = QPushButton('Edit plot labels…'); row.addWidget(self.settings)
        self.save = QPushButton('Save port diagnostics JSON…'); row.addWidget(self.save)
        layout.addLayout(row)
        filters = QHBoxLayout(); filters.addWidget(QLabel('Plot ports:')); self.port_checks=[]
        for i in range(6):
            cb=QCheckBox(str(i+1)); cb.setChecked(True); filters.addWidget(cb); self.port_checks.append(cb)
            cb.toggled.connect(self.redraw)
        filters.addStretch(1); layout.addLayout(filters)
        self.tabs=QTabWidget(); layout.addWidget(self.tabs,1)
        self.table=QTableWidget(6,len(HEADERS)); self.table.setHorizontalHeaderLabels(HEADERS)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.tabs.addTab(self.table,'Boundary ambiguity table')
        self.figures=[]; self.canvases=[]
        for name in ('Ambiguity vs margin','Detector ROI layout'):
            page=QWidget(); v=QVBoxLayout(page); fig=Figure(figsize=(9,6), constrained_layout=True)
            canvas=FigureCanvasQTAgg(fig); v.addWidget(NavigationToolbar2QT(canvas,page)); v.addWidget(canvas,1)
            self.figures.append(fig); self.canvases.append(canvas); self.tabs.addTab(page,name)
        self.notes=QPlainTextEdit(); self.notes.setReadOnly(True); self.tabs.addTab(self.notes,'Summary / guide')
        for w in (self.population,self.layout_choice,self.group,self.acquisition,self.threshold): w.currentIndexChanged.connect(self.redraw)
        for w in (self.log,self.fraction): w.toggled.connect(self.redraw)
        self.tabs.currentChanged.connect(self.redraw); self.save.clicked.connect(self.save_report); self.settings.clicked.connect(self.edit_labels)
        self.set_data(None)

    def set_pending_rois(self, rois):
        self.pending_rois=rois
        self.update_selection(self.context)
        self.redraw()

    def set_data(self,data):
        self.data=data; self.audit=getattr(data,'localization',None); self.ports=getattr(self.audit,'ports',None)
        self.context=None
        self.threshold.blockSignals(True); self.acquisition.blockSignals(True)
        self.threshold.clear(); self.acquisition.clear(); self.acquisition.addItem('All acquisitions')
        if self.ports is not None:
            for t in self.ports.thresholds: self.threshold.addItem(f'{t:g}',float(t))
            self.threshold.setCurrentIndex(int(np.flatnonzero(self.ports.thresholds==self.audit.config.map_threshold_keV)[0]))
            for i,_ in self.ports.acquisitions:
                name=data.t3p_files[i] if data is not None and 0 <= i < len(data.t3p_files) else str(i)
                self.acquisition.addItem(Path(name).name,i)
        self.threshold.blockSignals(False); self.acquisition.blockSignals(False)
        self.save.setEnabled(self.ports is not None)
        self.update_selection(None); self.redraw()

    def update_selection(self,context):
        self.context=context
        if self.ports is None:
            msg='Load an IFM port ROI JSON and reconstruct with localization capture enabled.'
            if self.pending_rois is not None: msg+=f' Loaded: {Path(self.pending_rois.path).name}; not yet captured.'
        else:
            c=self.audit.config; r=self.ports.rois
            msg=(f'Captured {Path(r.path).name} ({"shared" if r.shared else "independent"} layouts); '
                 f'cuts {c.start_s:.12g}–{c.end_s:.12g} s, {c.energy_min_keV:g}–{c.energy_max_keV:g} keV. '
                 'Both ROI layouts are alternative selections on the same data, not separate measurements.')
            if self.pending_rois != r: msg+=' WARNING: loaded ROI settings changed; reconstruct to capture new regions.'
            if context is not None and not c.matches_selection(context['start_s'],context['end_s'],context['energy_min_keV'],context['energy_max_keV']):
                msg+=' WARNING: current preview/export cuts differ from captured cuts.'
        self.status.setText(msg)

    def _selection(self):
        p=self.population.currentIndex(); s=self.layout_choice.currentIndex(); k=self.threshold.currentIndex()
        g=self.group.currentIndex()-1; g=None if g<0 else g
        a=self.acquisition.currentIndex()-1
        state=None if a<0 else self.ports.acquisitions[a][1]
        return p,s,k,g,state

    def redraw(self,*_):
        tab=self.tabs.currentIndex()
        if tab<0: return
        has=self.ports is not None and self.threshold.currentIndex()>=0
        if has:
            p,s,k,g,state=self._selection(); rows=self.ports.rows(p,s,k,g,state)
            rois=self.ports.rois
        else:
            rows=[]; rois=self.pending_rois; s=self.layout_choice.currentIndex()
        if tab==0:
            self.table.clearContents()
            for i in range(6):
                row=rows[i] if has else None
                vals=[i+1]+(['—']*(len(HEADERS)-1))
                if row and row['defined']:
                    pct=row['ambiguity_percent_of_usable_touching']
                    vals=[i+1,row['pixel_count'],row['nominal_inside'],row['touching'],row['unusable_touching'],row['exact_boundary_ties'],row['inside_to_outside'],row['outside_to_inside'],row['boundary_ambiguities'],'n/a' if pct is None else f'{pct:.6g}%',row['min_count'],row['max_count'],*['n/a' if row[key] is None else f'{row[key]:.6g}%' for key in ('decrease_percent','increase_percent')]]
                elif row: vals[1]='Undefined'
                for j,v in enumerate(vals):
                    item=QTableWidgetItem(f'{v:,}' if isinstance(v,int) else str(v)); item.setTextAlignment(Qt.AlignmentFlag.AlignCenter); self.table.setItem(i,j,item)
            return
        if tab==3:
            lines=['Port membership validation — phase 2', '',
                'ROI bounds: x0 ≤ x < x1, y0 ≤ y < y1. Coordinates are the same as the HDF5 detector coordinates.',
                'Nominal inside: representative maximum-energy pixel lies in ROI.',
                'Touches ROI: at least one constituent hit lies in ROI, regardless of energy.',
                'Inside → outside: nominal inside, but a competing hit outside has Emax−E ≤ threshold.',
                'Outside → inside: nominal outside, but a competing hit inside has Emax−E ≤ threshold.',
                'Exact boundary ties: same rule at zero energy margin.',
                '% usable touching: all ambiguous / fully usable clusters touching that port. Unusable clusters are excluded from energy-based ambiguity and reported separately.',
                'Repeated hits do not inflate counts. All competing positions are considered. Hit-count groups are raw constituent hit counts.',
                'A cluster can affect multiple ports. Shared out/in layouts are identical alternative selections, not extra photons.',
                'No photon is repositioned, discarded or added. These are sensitivity diagnostics, not a physical confidence probability.',
                'Strict/inclusive count intervals hold unusable nominal assignments fixed; see Port Occupancy Sensitivity for temporal tests on captured export-selected photons. Changing ROI, thresholds or cuts requires reconstruction; changing display settings does not.']
            if has:
                lines += ['',f'ROI SHA256: {rois.sha256}',f'Margin: {self.ports.thresholds[k]:g} keV','']
                for row in rows:
                    if row['defined']:
                        lines.append(f"Port {row['port']}: bounds {row['bounds']}, nominal {row['nominal_inside']:,}, exact boundary ties {row['exact_boundary_ties']:,}, ambiguous {row['boundary_ambiguities']:,}, unusable nominal {row['unclassified_nominal_inside']:,}.")
                    else: lines.append(f"Port {row['port']}: undefined.")
            self.notes.setPlainText('\n'.join(lines)); return
        fig=self.figures[tab-1]; fig.clear(); ax=fig.add_subplot(111)
        chosen=[i for i,c in enumerate(self.port_checks) if c.isChecked()]
        if tab==1 and has:
            legend=False
            for i in chosen:
                if not rows[i]['defined']: continue
                values=[]
                for j in range(len(self.ports.thresholds)):
                    r=self.ports.rows(p,s,j,g,state)[i]
                    values.append(r['ambiguity_percent_of_usable_touching'] if self.fraction.isChecked() else r['boundary_ambiguities'])
                values=np.array([np.nan if v is None else v for v in values],dtype=float)
                if np.isfinite(values).any():
                    ax.plot(self.ports.thresholds,values,'o-',label=f'Port {i+1}'); legend=True
            if self.log.isChecked() and any(np.any(np.asarray(line.get_ydata())>0) for line in ax.lines): ax.set_yscale('log')
            if legend: ax.legend()
            ax.grid(alpha=.2); ax.set(title=self.labels[0][0],xlabel=self.labels[0][1],ylabel='% usable touching' if self.fraction.isChecked() else self.labels[0][2])
        elif tab==2 and rois is not None:
            ax.set(xlim=(-.5,511.5),ylim=(-.5,255.5),aspect='equal',title=self.labels[1][0],xlabel=self.labels[1][1],ylabel=self.labels[1][2])
            ax.axvline(255.5,color='grey',ls='--',lw=1)
            for i,bounds in enumerate(rois.sets[s]):
                if bounds is None or i not in chosen: continue
                x0,x1,y0,y1=bounds; color=f'C{i}'
                ax.add_patch(Rectangle((x0-.5,y0-.5),x1-x0,y1-y0,fill=False,edgecolor=color,lw=2))
                extra=f"\n{rows[i]['boundary_ambiguities']:,} amb." if has else ''
                ax.annotate(f'P{i+1}{extra}',((x0+x1-1)/2,y1-.5),xytext=(0,6),textcoords='offset points',ha='center',color=color,fontsize=8)
            ax.grid(alpha=.13)
        else:
            ax.text(.5,.5,'No port diagnostics captured',ha='center',va='center',transform=ax.transAxes); ax.set_axis_off()
        self.canvases[tab-1].draw_idle()

    def edit_labels(self):
        d=QDialog(self); d.setWindowTitle('Port diagnostic plot labels'); f=QFormLayout(d); widgets=[]
        for i,labels in enumerate(self.labels):
            for name,value in zip(('Title','X label','Y label'),labels):
                e=QLineEdit(value); f.addRow(f'Plot {i+1} {name}',e); widgets.append(e)
        b=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel)
        b.accepted.connect(d.accept); b.rejected.connect(d.reject); f.addRow(b)
        if d.exec()==QDialog.DialogCode.Accepted:
            self.labels=[[w.text() for w in widgets[i:i+3]] for i in (0,3)]; self.redraw()

    def save_report(self):
        if self.ports is None: return
        path,_=QFileDialog.getSaveFileName(self,'Save port diagnostics','port_localization_diagnostics.json','JSON (*.json)')
        if not path: return
        try: self.ports.save_report(path,self.audit,self.data)
        except Exception as exc: QMessageBox.warning(self,'Port report',str(exc))
