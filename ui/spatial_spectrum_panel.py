"""Interactive spatial spectra of already-reconstructed photon events."""
from __future__ import annotations
import math
from pathlib import Path
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QWidget,QVBoxLayout,QHBoxLayout,QFormLayout,QLabel,QLineEdit,
    QCheckBox,QComboBox,QPushButton,QListWidget,QListWidgetItem,QPlainTextEdit,QTabWidget,
    QMessageBox,QSplitter,QScrollArea)
from analysis.spatial_spectra import (Region, parse_pixels, union_region, spatial_spectra, MAX_REGIONS)
from ui.spatial_spectrum_plot import draw_spatial_spectra, draw_region_map


class SpatialSpectrumPanel(QWidget):
    def __init__(self, runner, parent=None):
        super().__init__(parent)
        self.runner=runner; self.data=None; self.context=None; self.rois=None
        self.hit_map=None; self.report=None; self.regions=[]; self.busy=False
        self.corner=None; self.map_ax=None
        outer=QVBoxLayout(self)
        self.status=QLabel(); self.status.setWordWrap(True); outer.addWidget(self.status)
        split=QSplitter(Qt.Orientation.Horizontal); outer.addWidget(split,1)
        scroll=QScrollArea(); scroll.setWidgetResizable(True); controls=QWidget(); v=QVBoxLayout(controls)
        scroll.setWidget(controls); split.addWidget(scroll)
        form=QFormLayout(); self.name=QLineEdit(); self.name.setPlaceholderText('Optional region name')
        self.pixels=QLineEdit(); self.pixels.setPlaceholderText('114,208; 115,208')
        self.rect=QLineEdit(); self.rect.setPlaceholderText('114,118,207,211')
        form.addRow('Region name',self.name); form.addRow('Pixels x,y; ...',self.pixels)
        form.addRow('ROI x0,x1,y0,y1',self.rect); v.addLayout(form)
        row=QHBoxLayout(); self.add_pixels=QPushButton('Add pixel group'); self.add_rect=QPushButton('Add ROI')
        row.addWidget(self.add_pixels); row.addWidget(self.add_rect); v.addLayout(row)
        self.add_pixels.clicked.connect(self.add_pixel_group); self.add_rect.clicked.connect(self.add_rectangle)
        self.pick=QComboBox(); self.pick.addItems(['Map: inspect / zoom','Map: append clicked pixel','Map: two corners of ROI'])
        self.pick.currentIndexChanged.connect(self.reset_corner); v.addWidget(self.pick)
        hint=QLabel('Coordinates are zero-based. ROI upper bounds are exclusive. Map clicks fill the fields; click Add to create a region. Disable pan/zoom before picking.'); hint.setWordWrap(True); v.addWidget(hint)
        self.layout_choice=QComboBox(); self.layout_choice.addItems(['Object-out','Object-in'])
        self.port_choice=QComboBox(); self.port_choice.addItems([f'Port {i}' for i in range(1,7)]+['All defined ports'])
        row=QHBoxLayout(); row.addWidget(self.layout_choice); row.addWidget(self.port_choice); v.addLayout(row)
        self.add_port=QPushButton('Add port ROI(s) from loaded JSON'); self.add_port.clicked.connect(self.add_ports); v.addWidget(self.add_port)
        v.addWidget(QLabel('Regions (check to display; selected rows can be removed)'))
        self.region_list=QListWidget(); self.region_list.setMinimumHeight(105); v.addWidget(self.region_list)
        self.region_list.itemChanged.connect(self.draw_spectrum)
        row=QHBoxLayout(); self.remove=QPushButton('Remove highlighted'); self.clear=QPushButton('Clear regions')
        self.remove.clicked.connect(self.remove_region); self.clear.clicked.connect(self.clear_regions)
        row.addWidget(self.remove); row.addWidget(self.clear); v.addLayout(row)
        self.union=QCheckBox('Also calculate union of all defined regions'); self.union.toggled.connect(self.invalidate); v.addWidget(self.union)
        form=QFormLayout(); self.fields={}
        for key,label,val in [('energy_min_keV','Spectrum minimum (keV)','0'),('energy_max_keV','Spectrum maximum (keV)','80'),('bin_width_keV','Bin width (keV)','0.25')]:
            field=QLineEdit(val); self.fields[key]=field; form.addRow(label,field); field.textChanged.connect(self.invalidate)
        v.addLayout(form)
        self.run=QPushButton('Calculate spatial spectra'); self.run.clicked.connect(self.calculate); v.addWidget(self.run)
        row=QHBoxLayout(); self.total=QCheckBox('Total per region'); self.total.setChecked(True)
        self.log=QCheckBox('Log counts'); self.normalize=QCheckBox('Normalize each curve')
        for w in (self.total,self.log,self.normalize): row.addWidget(w); w.toggled.connect(self.draw_spectrum)
        v.addLayout(row); v.addWidget(QLabel('Individual cluster sizes (constituent hits)'))
        self.size_list=QListWidget(); self.size_list.setMinimumHeight(90); self.size_list.itemChanged.connect(self.draw_spectrum); v.addWidget(self.size_list)
        row=QHBoxLayout(); all_sizes=QPushButton('All sizes'); none=QPushButton('Clear sizes')
        all_sizes.clicked.connect(lambda:self.check_sizes(True)); none.clicked.connect(lambda:self.check_sizes(False)); row.addWidget(all_sizes); row.addWidget(none); v.addLayout(row); v.addStretch()
        self.tabs=QTabWidget(); split.addWidget(self.tabs); split.setSizes([370,750]); split.setStretchFactor(1,1)
        self.map_fig=Figure(constrained_layout=True); self.map_canvas=FigureCanvasQTAgg(self.map_fig)
        self.map_toolbar=NavigationToolbar2QT(self.map_canvas,self)
        map_page=QWidget(); mv=QVBoxLayout(map_page); mv.addWidget(self.map_toolbar); mv.addWidget(self.map_canvas,1)
        self.tabs.addTab(map_page,'Detector / ROI map'); self.map_canvas.mpl_connect('button_press_event',self.map_click)
        self.fig=Figure(constrained_layout=True); self.canvas=FigureCanvasQTAgg(self.fig)
        page=QWidget(); pv=QVBoxLayout(page); pv.addWidget(NavigationToolbar2QT(self.canvas,self)); pv.addWidget(self.canvas,1); self.tabs.addTab(page,'Spectra')
        self.summary=QPlainTextEdit(); self.summary.setReadOnly(True); self.tabs.addTab(self.summary,'Counts / rarity')
        self.draw_map(); self.invalidate()

    def reset_corner(self,*_): self.corner=None

    def map_click(self,event):
        if self.busy or self.pick.currentIndex()==0 or event.inaxes!=self.map_ax or event.button!=1 or self.map_toolbar.mode: return
        if event.xdata is None or event.ydata is None: return
        x,y=math.floor(event.xdata+.5),math.floor(event.ydata+.5)
        if not(0<=x<512 and 0<=y<256): return
        if self.pick.currentIndex()==1:
            previous=self.pixels.text().strip().rstrip(';'); self.pixels.setText((previous+'; ' if previous else '')+f'{x},{y}')
        elif self.corner is None:
            self.corner=(x,y); self.status.setText(f'First ROI corner: ({x},{y}). Click opposite pixel corner.')
        else:
            a,b=self.corner; self.corner=None
            self.rect.setText(f'{min(a,x)},{max(a,x)+1},{min(b,y)},{max(b,y)+1}'); self.refresh_status()

    def warning(self,exc): QMessageBox.warning(self,'Spatial energy spectra',str(exc))

    def append_regions(self,regions):
        try:
            names={r.name for r in self.regions}
            if len(self.regions)+len(regions)>MAX_REGIONS: raise ValueError(f'Maximum {MAX_REGIONS} comparison regions.')
            for r in regions:
                r.mask()
                if r.name in names or r.name=='Combined union': raise ValueError(f'Duplicate or reserved name: {r.name}')
                names.add(r.name)
        except Exception as exc: self.warning(exc); return
        self.regions.extend(regions); self.update_region_list(); self.invalidate(); self.draw_map()

    def add_pixel_group(self):
        try: r=parse_pixels(self.name.text().strip() or f'Pixels: {self.pixels.text().strip()}',self.pixels.text())
        except Exception as exc: self.warning(exc); return
        self.append_regions([r])

    def add_rectangle(self):
        try:
            b=tuple(map(int,self.rect.text().split(','))); r=Region(self.name.text().strip() or f'ROI {b}',(b,)); r.mask()
        except Exception as exc: self.warning(exc); return
        self.append_regions([r])

    def add_ports(self):
        if self.rois is None: return
        k=self.layout_choice.currentIndex(); boxes=self.rois.sets[k]; i=self.port_choice.currentIndex()
        indices=range(6) if i==6 else [i]
        regions=[Region(f'{self.layout_choice.currentText()} P{j+1}',(boxes[j],)) for j in indices if boxes[j] is not None]
        if not regions: self.warning('No defined ROI for that selection.'); return
        self.append_regions(regions)

    def remove_region(self):
        i=self.region_list.currentRow()
        if 0<=i<len(self.regions): self.regions.pop(i); self.update_region_list(); self.invalidate(); self.draw_map()

    def clear_regions(self): self.regions=[]; self.update_region_list(); self.invalidate(); self.draw_map()

    def update_region_list(self):
        self.region_list.blockSignals(True); self.region_list.clear()
        for r in self.regions:
            item=QListWidgetItem(f'{r.name} ({int(r.mask().sum())} pixels)'); item.setToolTip(str(r.bounds))
            item.setData(Qt.ItemDataRole.UserRole,r.name); item.setCheckState(Qt.CheckState.Checked); self.region_list.addItem(item)
        self.region_list.blockSignals(False)

    def set_data(self,data): self.data=data; self.context=None; self.hit_map=None; self.invalidate(); self.draw_map()
    def set_pending_rois(self,rois): self.rois=rois; self.refresh_status()
    def update_selection(self,context,hit_map):
        c=None if context is None else {k:context[k] for k in ('start_s','end_s')}
        if c!=self.context: self.context=c; self.invalidate()
        self.hit_map=hit_map; self.draw_map(); self.refresh_status()
    def set_busy(self,busy):
        self.busy=busy
        for w in (self.name,self.pixels,self.rect,self.pick,self.layout_choice,self.port_choice,self.add_pixels,self.add_rect,self.remove,self.clear,self.union,*self.fields.values()): w.setEnabled(not busy)
        self.refresh_status()
    def refresh_status(self):
        ready=self.data is not None and self.context is not None
        self.run.setEnabled(ready and bool(self.regions) and not self.busy)
        self.add_port.setEnabled(self.rois is not None and not self.busy)
        msg='Reconstruct and refresh the QC preview to select a time interval.'
        if ready: msg=f'Time interval: {self.context["start_s"]:.12g}–{self.context["end_s"]:.12g} s. Independent spectrum energy range; no change to export cuts.'
        if self.rois is not None: msg+=' Loaded ROI JSON: '+Path(self.rois.path).name+'. Added port regions are coordinate snapshots.'
        self.status.setText(msg)
    def invalidate(self,*_):
        self.report=None; self.size_list.blockSignals(True); self.size_list.clear(); self.size_list.blockSignals(False)
        # Remove synthetic union row if present; it is not an editable definition.
        if self.region_list.count()>len(self.regions): self.update_region_list()
        self.summary.setPlainText('Calculate spatial spectra to see per-region counts and exact cluster sizes.')
        self.draw_spectrum(); self.refresh_status()
    def calculate(self):
        if self.busy or self.data is None or self.context is None or not self.regions: return
        try:
            cfg={**self.context,**{k:float(w.text()) for k,w in self.fields.items()}}
            regs=tuple(self.regions)
            if self.union.isChecked(): regs+=(union_region('Combined union',regs),)
            if len(regs)>MAX_REGIONS: raise ValueError('Select fewer regions when calculating the combined union.')
            data=self.data
        except Exception as exc: self.warning(exc); return
        self.invalidate(); self.runner(lambda progress:spatial_spectra(data,regs,**cfg,progress=progress),self.finished,'Calculating spatial spectra…')
    def finished(self,report):
        self.report=report
        if len(report['results'])>len(self.regions):
            self.region_list.blockSignals(True); item=QListWidgetItem('Combined union'); item.setData(Qt.ItemDataRole.UserRole,'Combined union'); item.setCheckState(Qt.CheckState.Checked); self.region_list.addItem(item); self.region_list.blockSignals(False)
        self.size_list.blockSignals(True)
        for k in sorted({k for r in report['results'] for k in r['time_counts']}):
            item=QListWidgetItem(f'{k} hits'); item.setData(Qt.ItemDataRole.UserRole,k); item.setCheckState(Qt.CheckState.Unchecked); self.size_list.addItem(item)
        self.size_list.blockSignals(False)
        lines=[f'Time {report["start_s"]:.12g}–{report["end_s"]:.12g} s; energy {report["energy_min_keV"]:g}–{report["energy_max_keV"]:g} keV; bins {report["bin_width_keV"]:g} keV.', 'Counts use reconstructed representative pixels, not raw constituent hits. Different regions may overlap; union deduplicates.']
        for r in report['results']:
            lines += ['',f'{r["region"].name}: {r["pixels"]:,} pixels, bounds {r["region"].bounds}',f'Time-selected clusters {r["time_total"]:,}; plotted {r["selected_total"]:,}; invalid calibration {r["invalid"]:,}; outside energy {r["outside_energy"]:,}',f'Largest constituent-hit size: time {r["largest_time_size"]}; plotted {r["largest_selected_size"]}', 'Size | Time count | Time % | Spectrum count | Spectrum %']
            for k,n in sorted(r['time_counts'].items()):
                s=r['selected_counts'].get(k,0); frac=f'{100*s/r["selected_total"]:.6g}%' if r['selected_total'] else 'n/a'
                lines.append(f'{k} | {n:,} | {100*n/r["time_total"]:.6g}% | {s:,} | {frac}')
        self.summary.setPlainText('\n'.join(lines)); self.tabs.setCurrentIndex(1); self.draw_spectrum(); self.refresh_status()
    def check_sizes(self,checked):
        self.size_list.blockSignals(True)
        for i in range(self.size_list.count()): self.size_list.item(i).setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
        self.size_list.blockSignals(False); self.draw_spectrum()
    @staticmethod
    def checked(widget): return {widget.item(i).data(Qt.ItemDataRole.UserRole) for i in range(widget.count()) if widget.item(i).checkState()==Qt.CheckState.Checked}
    def draw_spectrum(self,*_):
        self.fig.clear(); ax=self.fig.add_subplot(111)
        if self.report is None: ax.text(.5,.5,'Add regions and calculate spectra',transform=ax.transAxes,ha='center'); ax.set_axis_off()
        else: draw_spatial_spectra(ax,self.report,self.checked(self.region_list),self.checked(self.size_list),self.total.isChecked(),self.log.isChecked(),self.normalize.isChecked())
        self.canvas.draw_idle()
    def draw_map(self):
        self.map_fig.clear(); self.map_ax=self.map_fig.add_subplot(111); draw_region_map(self.map_ax,self.hit_map,self.regions); self.map_canvas.draw_idle()
