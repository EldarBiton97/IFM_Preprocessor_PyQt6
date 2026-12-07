"""Standalone two-chip AdvaPIX Timepix3 calibration XML analyzer (PyQt6).

Run: python calibration_matrix_analyzer.py [optional_calibration.xml]
Dependencies: numpy, matplotlib, PyQt6. Does not modify XML or preprocessor.
Numerical conventions from IFM_Preprocessor_PyQt6/core/calibration.py:
    T(E) = a*E + b - c/(E-t)
    global matrixIdx = chip*65536 + local index (zero based)
    admissibility: finite E > max(0,t); prefer plus-square-root expression.
The XML order and float64 byte interpretation match the preprocessor; physical
correspondence and calibration accuracy require independent validation.
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np

SIDE = 256
CHIP_PIXELS = SIDE**2
N_PIXELS = 2*CHIP_PIXELS
NAMES = ('a', 'b', 'c', 't')
UNITS = ('ToT counts/keV', 'ToT counts', 'ToT counts·keV', 'keV')
COLORS = ('#2474ad', '#c47b20')


def load_xml(path):
    """Concatenate same-name XML tags in document order, like preprocessor."""
    path = Path(path)
    raw = path.read_bytes()
    root = ET.fromstring(raw)
    arrays, layout = [], {}
    for name in NAMES:
        tagname = 'calib' + name
        tags = root.findall('.//' + tagname)
        if not tags:
            raise ValueError(f'Missing {tagname}; expected unnamespaced preprocessor XML format.')
        parts = []
        for i, tag in enumerate(tags):
            try:
                payload = base64.b64decode(''.join((tag.text or '').split()), validate=True)
            except ValueError as exc:
                raise ValueError(f'Invalid base64 in {tagname} tag {i+1}') from exc
            if not payload or len(payload) % 8:
                raise ValueError(f'{tagname} tag {i+1}: not a nonempty float64 array')
            parts.append(np.frombuffer(payload, dtype=np.float64))
        layout[name] = [len(p) for p in parts]
        arrays.append(np.concatenate(parts))
    lengths = [len(a) for a in arrays]
    if len(set(lengths)) != 1 or lengths[0] < N_PIXELS:
        raise ValueError(f'Expected equal lengths of at least {N_PIXELS}; got {lengths}')
    warnings = []
    if lengths[0] != N_PIXELS:
        warnings.append(f'{lengths[0]} coefficients per parameter; only first {N_PIXELS} used, matching accepted detector indices.')
    if len({tuple(v) for v in layout.values()}) != 1:
        warnings.append('Tag segment lengths differ by coefficient. Concatenation follows original code; verify ordering with vendor.')
    return np.stack([a[:N_PIXELS] for a in arrays]), dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest(), tag_lengths=layout, total_per_coefficient=lengths[0], warnings=warnings, byte_order=sys.byteorder)


def coordinates(idx):
    """Global index -> chip, local index, local x/y and detector x/y."""
    idx = np.asarray(idx, dtype=np.int64)
    if np.any((idx < 0) | (idx >= N_PIXELS)):
        raise ValueError('Global matrix index outside detector')
    chip, local = idx // CHIP_PIXELS, idx % CHIP_PIXELS
    lx, ly = local // SIDE, local % SIDE
    x = np.where(chip == 0, lx, 511-lx)
    y = np.where(chip == 0, 255-ly, ly)
    return chip, local, lx, ly, x, y


def detector_map(values):
    """Map scalar values into [y,x] array; display with origin='lower'."""
    values = np.asarray(values)
    if values.shape != (N_PIXELS,):
        raise ValueError('Need one value for every global pixel index')
    *_, x, y = coordinates(np.arange(N_PIXELS))
    result = np.empty((SIDE, 2*SIDE), dtype=values.dtype)
    result[y, x] = values
    return result


def forward(coeff, energy):
    a,b,c,t = coeff
    with np.errstate(all='ignore'):
        v = a*energy+b-c/(energy-t)
        return np.where(energy != t, v, np.nan)


def slope(coeff, energy):
    a,_,c,t = coeff
    with np.errstate(all='ignore'):
        return np.where(energy != t, a+c/(energy-t)**2, np.nan)


def invert(coeff, tot, allow_zero=False):
    """Vectorized observer, same arithmetic and root priority as preprocessor.

    Invalid coefficients/discriminants are flagged, not repaired. For finite
    ordinary coefficients this agrees with the preprocessor. The optional T=0
    extrapolation is a model diagnostic only, never a recorded-hit inversion.
    """
    a,b,c,t = np.asarray(coeff, dtype=float)
    T = np.asarray(tot, dtype=float)
    finite = np.isfinite(a)&np.isfinite(b)&np.isfinite(c)&np.isfinite(t)
    eligible = finite & (a != 0) & np.isfinite(T) & ((T >= 0) if allow_zero else (T > 0))
    with np.errstate(all='ignore'):
        B = b-a*t-T
        C = T*t-b*t-c
        D = B*B-4.0*a*C
        evaluated = eligible & np.isfinite(D) & (D >= 0)
        root = np.sqrt(np.where(evaluated,D,np.nan))
        r1 = (-B+root)/(2.0*a)
        r2 = (-B-root)/(2.0*a)
        minimum = np.maximum(0,t)
        ok1 = evaluated & np.isfinite(r1) & (r1 > minimum)
        ok2 = evaluated & np.isfinite(r2) & (r2 > minimum)
        selected = np.where(ok1,r1,np.where(ok2,r2,np.nan))
    return dict(discriminant=D, root1=r1, root2=r2, selected=selected,
                evaluated=evaluated, negative_discriminant=eligible & np.isfinite(D)&(D<0),
                nonfinite_discriminant=eligible & ~np.isfinite(D),
                nonfinite_roots=evaluated & ~(np.isfinite(r1)&np.isfinite(r2)),
                both_positive=evaluated & np.isfinite(r1)&np.isfinite(r2)&(r1>0)&(r2>0),
                both_admissible=ok1&ok2, distinct_admissible=ok1&ok2&(r1!=r2),
                neither_admissible=evaluated & ~(ok1|ok2), repeated_root=evaluated&(D==0))


def diagnostics(coeff, threshold, reference, tot):
    """Per physical pixel at chosen probe conditions, never hit weighted."""
    a,b,c,t = coeff
    q = invert(coeff,tot)
    threshold_tot = forward(coeff,threshold)
    reference_tot = forward(coeff,reference)
    reference_slope = slope(coeff,reference)
    # Only evaluate forward quantities on the preprocessor's admissible domain.
    finite = np.all(np.isfinite(coeff),axis=0)
    threshold_domain = finite & (threshold > np.maximum(0,t))
    reference_domain = finite & (reference > np.maximum(0,t))
    threshold_tot = np.where(threshold_domain,threshold_tot,np.nan)
    reference_tot = np.where(reference_domain,reference_tot,np.nan)
    reference_slope = np.where(reference_domain,reference_slope,np.nan)
    e0 = invert(coeff,0,allow_zero=True)['selected']
    flags = dict(nonfinite_coefficients=~finite, zero_a=a==0, negative_a=a<0,
                 negative_c=c<0, zero_c=c==0, threshold_not_above_asymptote=~threshold_domain & finite,
                 reference_not_above_asymptote=~reference_domain & finite,
                 nonpositive_threshold_tot=np.isfinite(threshold_tot)&(threshold_tot<=0),
                 nonpositive_reference_slope=np.isfinite(reference_slope)&(reference_slope<=0),
                 inversion_failed=~np.isfinite(q['selected']),
                 below_nominal_threshold=np.isfinite(q['selected'])&(q['selected']<threshold))
    for k in ('negative_discriminant','nonfinite_discriminant','nonfinite_roots','both_positive','both_admissible','distinct_admissible','neither_admissible','repeated_root'):
        flags[k]=q[k]
    values = dict(a=a,b=b,c=c,t=t, threshold_tot=threshold_tot, reference_tot=reference_tot,
                  reference_slope=reference_slope, extrapolated_zero_tot_energy=e0,
                  root1=q['root1'],root2=q['root2'], selected_energy=q['selected'])
    return values, flags


def stats(v):
    v=np.asarray(v); f=v[np.isfinite(v)]
    out={'finite':int(f.size),'nonfinite':int(v.size-f.size)}
    if f.size:
        out.update(min=float(f.min()),p01=float(np.percentile(f,1)),median=float(np.median(f)),
                   mean=float(f.mean()),std=float(f.std()),p99=float(np.percentile(f,99)),max=float(f.max()))
    return {k:(None if isinstance(v,float) and not np.isfinite(v) else v) for k,v in out.items()}


def make_report(meta,values,flags,threshold,reference,tot):
    report={'source':meta,'settings':dict(nominal_threshold_keV=threshold,reference_energy_keV=reference,probe_tot_counts=tot),
            'interpretation':'Counts are physical pixel indices, not recorded hits. Root flags overlap and apply at chosen ToT only. T=0 estimate is extrapolation, not measured threshold.', 'groups':{}}
    for label,sl in [('all',slice(None)),('chip0',slice(0,CHIP_PIXELS)),('chip1',slice(CHIP_PIXELS,None))]:
        report['groups'][label]={'pixel_count':int(len(values['a'][sl])), 'statistics':{k:stats(v[sl]) for k,v in values.items()},'flags':{k:int(np.count_nonzero(v[sl])) for k,v in flags.items()}}
    return report


def run_gui(initial_xml=None):
    # Lazy GUI imports keep the numerical functions independently testable.
    from PyQt6.QtCore import Qt
    from PyQt6.QtGui import QFontDatabase
    from PyQt6.QtWidgets import (QApplication,QMainWindow,QWidget,QVBoxLayout,QHBoxLayout,
        QLabel,QPushButton,QComboBox,QSpinBox,QDoubleSpinBox,QTabWidget,QFileDialog,
        QMessageBox,QPlainTextEdit,QCheckBox,QFormLayout,QScrollArea,QLineEdit)
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
    from matplotlib.colors import ListedColormap

    class Plot(QWidget):
        def __init__(self):
            super().__init__(); layout=QVBoxLayout(self)
            self.fig=Figure(figsize=(10,7),layout='constrained'); self.canvas=FigureCanvasQTAgg(self.fig)
            layout.addWidget(NavigationToolbar2QT(self.canvas,self));layout.addWidget(self.canvas,1)
        def axes(self,nrows=2,ncols=2):
            self.fig.clear();return np.asarray(self.fig.subplots(nrows,ncols,squeeze=False)).ravel()
        def done(self): self.canvas.draw_idle()

    class Window(QMainWindow):
        def __init__(self):
            super().__init__();self.setWindowTitle('Timepix3 Calibration Matrix Analyzer');self.resize(1350,900)
            self.coeff=None;self.meta=None;self.values=None;self.flags=None;self.report=None
            root=QWidget();self.setCentralWidget(root); layout=QVBoxLayout(root)
            top=QHBoxLayout();layout.addLayout(top)
            load=QPushButton('Open calibration XML');load.clicked.connect(self.open_file);top.addWidget(load)
            self.path=QLabel('No XML loaded');self.path.setWordWrap(True);top.addWidget(self.path,1)
            for label,fn in [('Export JSON report',self.export_json),('Export pixel CSV',self.export_csv),('Save current plot',self.save_plot)]:
                btn=QPushButton(label);btn.clicked.connect(fn);top.addWidget(btn)
            controls=QHBoxLayout();layout.addLayout(controls)
            self.threshold=self.double(5.011453,0,1000,6); self.reference=self.double(26.5,0.001,1000,3)
            self.tot=QSpinBox();self.tot.setRange(1,1023);self.tot.setValue(15)
            self.scope=QComboBox();self.scope.addItems(['Both chips','Chip 0','Chip 1'])
            self.indexing=QComboBox();self.indexing.addItems(['Global index (0-based)','Global number (1-based)','Local index (0-based)'])
            self.bins=QSpinBox();self.bins.setRange(5,1000);self.bins.setValue(100)
            self.robust=QCheckBox('Robust plot limits (1–99%)');self.robust.setChecked(False)
            for name,w in [('Threshold (keV)',self.threshold),('Reference (keV)',self.reference),('Probe ToT',self.tot),('Scope',self.scope),('Pixel axis',self.indexing),('Bins',self.bins)]:
                group=QVBoxLayout();group.addWidget(QLabel(name));group.addWidget(w);controls.addLayout(group)
            controls.addWidget(self.robust)
            refresh=QPushButton('Refresh / recompute');refresh.clicked.connect(self.refresh);controls.addWidget(refresh)
            layout.addWidget(QLabel('Probe ToT is hypothetical, not acquisition data. Change settings and click Refresh. Map orientation follows preprocessor.'))
            self.tabs=QTabWidget();layout.addWidget(self.tabs,1)
            self.summary=QPlainTextEdit();self.summary.setReadOnly(True);self.summary.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont));self.summary.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap);self.tabs.addTab(self.summary,'Summary / diagnostics')
            self.index_plot=Plot();self.tabs.addTab(self.index_plot,'Coefficients vs pixel')
            self.dist_plot=Plot();self.tabs.addTab(self.dist_plot,'Coefficient histograms')
            self.map_plot=Plot();self.tabs.addTab(self.map_plot,'Coefficient maps')
            self.response_plot=Plot();self.tabs.addTab(self.response_plot,'Response maps')
            flagtab=QWidget();fl=QVBoxLayout(flagtab);fr=QHBoxLayout();fl.addLayout(fr)
            self.flag_select=QComboBox();fr.addWidget(QLabel('Diagnostic flag'));fr.addWidget(self.flag_select,1)
            self.flag_plot=Plot();fl.addWidget(self.flag_plot,1);self.tabs.addTab(flagtab,'Diagnostic maps')
            inspect=QWidget();il=QVBoxLayout(inspect);ir=QHBoxLayout();il.addLayout(ir)
            self.pixel=QSpinBox();self.pixel.setRange(0,N_PIXELS-1)
            self.emax=self.double(60,0.1,1000,2);self.inverse_max=QSpinBox();self.inverse_max.setRange(1,1023);self.inverse_max.setValue(150)
            for name,w in [('Global pixel index',self.pixel),('Forward maximum E (keV)',self.emax),('Inverse maximum ToT',self.inverse_max)]:ir.addWidget(QLabel(name));ir.addWidget(w)
            ir.addStretch();self.pixel_info=QLabel();self.pixel_info.setWordWrap(True);il.addWidget(self.pixel_info)
            self.pixel_plot=Plot();il.addWidget(self.pixel_plot,1);self.tabs.addTab(inspect,'Individual pixel curves')
            self.tabs.currentChanged.connect(self.draw_current)
            self.flag_select.currentIndexChanged.connect(lambda _:self.draw_current())
            for w in (self.pixel,self.emax,self.inverse_max):w.valueChanged.connect(lambda _:self.draw_current())
            self.statusBar().showMessage('Open a calibration XML to begin.')
            if initial_xml:self.load(initial_xml)

        @staticmethod
        def double(value,lo,hi,decimals):
            w=QDoubleSpinBox();w.setDecimals(decimals);w.setRange(lo,hi);w.setValue(value);return w

        def open_file(self):
            path,_=QFileDialog.getOpenFileName(self,'Calibration XML','','XML files (*.xml);;All files (*)')
            if path:self.load(path)

        def load(self,path):
            try:
                coeff,meta=load_xml(path)
            except Exception as exc:
                QMessageBox.critical(self,'XML loading failed',str(exc));return
            self.coeff,self.meta=coeff,meta;self.path.setText(str(path));self.refresh()

        def refresh(self):
            if self.coeff is None:return
            self.settings=(self.threshold.value(),self.reference.value(),self.tot.value())
            self.scope_used=self.scope.currentIndex();self.index_used=self.indexing.currentIndex();self.bins_used=self.bins.value();self.robust_used=self.robust.isChecked()
            self.values,self.flags=diagnostics(self.coeff,*self.settings)
            self.report=make_report(self.meta,self.values,self.flags,*self.settings)
            old=self.flag_select.currentText();self.flag_select.blockSignals(True);self.flag_select.clear();self.flag_select.addItems(list(self.flags));self.flag_select.setCurrentText(old);self.flag_select.blockSignals(False)
            self.show_summary();self.draw_current();self.statusBar().showMessage('Computed diagnostics for 131,072 physical pixel indices.')

        def chips(self):return [0,1] if self.scope_used==0 else [self.scope_used-1]
        def slices(self):return [(i,slice(i*CHIP_PIXELS,(i+1)*CHIP_PIXELS)) for i in self.chips()]
        def show_summary(self):
            r=self.report; threshold,reference,tot=self.settings
            lines=[f'XML: {self.meta["path"]}',f'SHA256: {self.meta["sha256"]}',f'Tag lengths: {self.meta["tag_lengths"]}',
                   f'Float64 byte order: {self.meta["byte_order"]} (same as preprocessor)',*['WARNING: '+w for w in self.meta['warnings']],
                   '',f'Nominal threshold {threshold:g} keV | reference {reference:g} keV | probe ToT {tot} counts',r['interpretation'],
                   'All coefficients are loaded; no calibration or detector measurements are changed.','',
                   f'{"Diagnostic":44s} {"All":>10s} {"Chip 0":>10s} {"Chip 1":>10s}']
            for k in self.flags:
                lines.append(f'{k:44s} '+ ' '.join(f'{r["groups"][g]["flags"][k]:10,d}' for g in ('all','chip0','chip1')))
            for g,group in r['groups'].items():
                lines+=['',f'--- {g.upper()} | {group["pixel_count"]:,} pixels ---',f'{"Quantity":31s} {"Finite":>8s} {"Min":>12s} {"P01":>12s} {"Median":>12s} {"Mean":>12s} {"Std":>12s} {"P99":>12s} {"Max":>12s}']
                for k,s in group['statistics'].items():
                    lines.append(f'{k:31s} {s["finite"]:8,d} '+ ' '.join(f'{(s.get(v) if s.get(v) is not None else float("nan")):12.5g}' for v in ('min','p01','median','mean','std','p99','max')))
            self.summary.setPlainText('\n'.join(lines))

        def draw_current(self,*_):
            if self.coeff is None or self.values is None:return
            tab=self.tabs.currentIndex()
            try:
                if tab==1:self.draw_coeff(False)
                elif tab==2:self.draw_coeff(True)
                elif tab==3:self.draw_maps(self.map_plot,NAMES,UNITS)
                elif tab==4:self.draw_maps(self.response_plot,('threshold_tot','reference_tot','reference_slope','selected_energy'),('ToT counts','ToT counts','ToT counts/keV','keV'))
                elif tab==5:self.draw_flag()
                elif tab==6:self.draw_pixel()
            except Exception as exc:
                self.statusBar().showMessage(f'Plot error: {exc}')
                QMessageBox.warning(self,'Plot error',str(exc))

        def draw_coeff(self,hist):
            plot=self.dist_plot if hist else self.index_plot; axes=plot.axes()
            for ax,name,unit in zip(axes,NAMES,UNITS):
                v=self.values[name];chosen=np.concatenate([v[s] for _,s in self.slices()]);finite=chosen[np.isfinite(chosen)]
                lo,hi=(np.percentile(finite,[1,99]) if self.robust_used else (finite.min(),finite.max())) if finite.size else (0,1)
                if lo==hi:lo,hi=lo-max(1,abs(lo)*.01),hi+max(1,abs(hi)*.01)
                edges=np.linspace(lo,hi,self.bins_used+1)
                for chip,s in self.slices():
                    y=v[s];good=np.isfinite(y);x=np.arange(CHIP_PIXELS)
                    if hist:
                        counts,_=np.histogram(y[good],bins=edges);excluded=int(good.sum()-counts.sum())
                        ax.stairs(counts,edges,color=COLORS[chip],label=f'Chip {chip} (outside: {excluded:,})')
                    else:
                        if self.index_used!=2:x=x+chip*CHIP_PIXELS+int(self.index_used==1)
                        # Plot ALL finite coefficient values, no subsampling.
                        ax.plot(x[good],y[good],'.',ms=1.1,alpha=.55,color=COLORS[chip],label=f'Chip {chip}')
                if not hist and self.robust_used:ax.set_ylim(lo,hi)
                ax.set(title=f'Coefficient {name} | nonfinite: {chosen.size-finite.size:,}',xlabel=f'{name} ({unit})' if hist else ('Pixel index (local)' if self.index_used==2 else 'Pixel number (global, 1-based)' if self.index_used==1 else 'Pixel index (global)'),ylabel='Physical pixels / bin' if hist else f'{name} ({unit})')
                if not hist and self.scope_used==0 and self.index_used!=2:ax.axvline(CHIP_PIXELS-0.5+int(self.index_used==1),color='gray',ls='--',lw=1)
                ax.grid(alpha=.2);ax.legend(fontsize=8)
            plot.done()

        def map_axis(self,ax,values,title,unit,flag=False):
            m=detector_map(values);chips=self.chips();left=chips[0]*SIDE;right=(chips[-1]+1)*SIDE
            m=m[:,left:right];f=m[np.isfinite(m)]
            cmap=ListedColormap(['#e1e5ea','#bd402e']) if flag else 'viridis'
            kwargs={'vmin':0,'vmax':1} if flag else {}
            if not flag and self.robust_used and f.size:
                lo,hi=np.percentile(f,[1,99]);
                if lo<hi:kwargs.update(vmin=lo,vmax=hi)
            im=ax.imshow(np.ma.masked_invalid(m.astype(float)),origin='lower',extent=(left-.5,right-.5,-.5,SIDE-.5),aspect='equal',interpolation='nearest',cmap=cmap,**kwargs)
            if len(chips)==2:ax.axvline(255.5,color='white',ls='--',lw=.7)
            ax.set(xlabel='Detector x',ylabel='Detector y',title=title)
            cb=ax.figure.colorbar(im,ax=ax,shrink=.75,extend='both' if self.robust_used and not flag and kwargs else 'neither');cb.set_label(unit)
            if flag:cb.set_ticks([0,1]);cb.set_ticklabels(['False','True'])

        def draw_maps(self,plot,keys,units):
            axes=plot.axes()
            for ax,k,u in zip(axes,keys,units):self.map_axis(ax,self.values[k],k.replace('_',' '),u)
            plot.done()

        def draw_flag(self):
            k=self.flag_select.currentText()
            if k not in self.flags:return
            ax=self.flag_plot.axes(1,1)[0];v=self.flags[k];n=sum(int(np.count_nonzero(v[s])) for _,s in self.slices())
            self.map_axis(ax,v,f'{k.replace("_"," ")}: {n:,} flagged pixels in scope','Flag',True);self.flag_plot.done()

        def draw_pixel(self):
            p=self.pixel.value();coeff=self.coeff[:,p];a,b,c,t=coeff;chip,local,lx,ly,x,y=coordinates(p)
            threshold,ref,T=self.settings;q=invert(coeff,T)
            self.pixel_info.setText(f'Global index {p:,} | number {p+1:,} | chip {chip}, local {local:,} | local ({lx},{ly}), detector ({x},{y})\n'+
                '  |  '.join(f'{k}={v:.8g}' for k,v in zip(NAMES,coeff))+f'\nProbe ToT {T}: E1={float(q["root1"]):.6g}, E2={float(q["root2"]):.6g}, selected={float(q["selected"]):.6g} keV')
            ax,inv,der,res=self.pixel_plot.axes();mx=self.emax.value();E=np.linspace(0,mx,2500)
            # Break at asymptote; never connect branches across the pole.
            for mask,label,color in [(E>max(0,t),'Admissible domain','#2474ad'),((E<=max(0,t))&(E!=t),'Other branch','#bd402e')]:
                if np.any(mask):ax.plot(E[mask],forward(coeff,E[mask]),color=color,label=label)
            if 0<=t<=mx:ax.axvline(t,color='gray',ls=':',label='t asymptote')
            ax.axhline(T,color='gray',ls='--',label='Probe ToT');ax.axvline(threshold,color='#c47b20',ls='--',label='Nominal threshold')
            if 0<=ref<=mx:ax.axvline(ref,color='#43946a',ls=':',label='Reference energy')
            for k,marker in [('root1','o'),('root2','x')]:
                r=float(q[k]);
                if np.isfinite(r) and 0<=r<=mx:ax.scatter(r,T,marker=marker,label=k,zorder=5)
            ax.set(xlabel='Energy (keV)',ylabel='ToT (counts)',title='Forward calibration curve',xlim=(0,mx),ylim=(-20,max(self.inverse_max.value(),T)*1.15));ax.legend(fontsize=7)
            TT=np.arange(1,self.inverse_max.value()+1);qq=invert(coeff[:,None],TT)
            inv.plot(TT,qq['root1'],label='Root 1',alpha=.6);inv.plot(TT,qq['root2'],label='Root 2',alpha=.6);inv.plot(TT,qq['selected'],'k--',lw=1.3,label='Selected')
            inv.axhline(threshold,color='#c47b20',ls='--');inv.set(xlabel='ToT (counts)',ylabel='Energy (keV)',title='Inverse: both roots and selection');inv.legend(fontsize=8)
            mask=E>max(0,t);der.plot(E[mask],slope(coeff,E[mask]));der.axhline(0,color='gray',ls='--');der.set(xlabel='Energy (keV)',ylabel='dToT/dE (counts/keV)',title='Forward slope on admissible domain');der.set_yscale('symlog',linthresh=1)
            with np.errstate(all='ignore'):residual=forward(coeff,qq['selected'])-TT
            res.plot(TT,residual,'.',ms=2);res.axhline(0,color='gray',ls='--');res.set(xlabel='ToT (counts)',ylabel='Forward(selected E) − ToT',title='Numerical inversion residual (not physical fit error)')
            for a0 in (ax,inv,der,res):a0.grid(alpha=.2)
            self.pixel_plot.done()

        def export_json(self):
            if self.report is None:return
            p,_=QFileDialog.getSaveFileName(self,'Export calibration report','calibration_report.json','JSON (*.json)')
            if p:
                try:Path(p).write_text(json.dumps(self.report,indent=2,allow_nan=False),encoding='utf-8');self.statusBar().showMessage(f'Saved {p}')
                except Exception as exc:QMessageBox.critical(self,'Export failed',str(exc))

        def export_csv(self):
            if self.values is None:return
            p,_=QFileDialog.getSaveFileName(self,'Export all pixels','calibration_pixels.csv','CSV (*.csv)')
            if not p:return
            try:
                ids=np.arange(N_PIXELS);coords=coordinates(ids);threshold,reference,tot=self.settings
                with open(p,'w',newline='',encoding='utf-8') as f:
                    writer=csv.writer(f);writer.writerow(['global_index','global_number','chip','local_index','local_x','local_y','detector_x','detector_y','nominal_threshold_keV','reference_energy_keV','probe_tot_counts',*self.values,*self.flags])
                    writer.writerows(zip(ids,ids+1,*coords,np.full(N_PIXELS,threshold),np.full(N_PIXELS,reference),np.full(N_PIXELS,tot),*self.values.values(),*(v.astype(np.uint8) for v in self.flags.values())))
                self.statusBar().showMessage(f'Saved all {N_PIXELS:,} pixels to {p}')
            except Exception as exc:QMessageBox.critical(self,'Export failed',str(exc))

        def save_plot(self):
            plots={1:self.index_plot,2:self.dist_plot,3:self.map_plot,4:self.response_plot,5:self.flag_plot,6:self.pixel_plot};plot=plots.get(self.tabs.currentIndex())
            if self.values is None or plot is None:return
            p,_=QFileDialog.getSaveFileName(self,'Save plot','calibration_plot.png','PNG (*.png);;PDF (*.pdf);;SVG (*.svg)')
            if p:
                try:plot.fig.savefig(p,dpi=200);self.statusBar().showMessage(f'Saved {p}')
                except Exception as exc:QMessageBox.critical(self,'Save failed',str(exc))

    app=QApplication.instance() or QApplication(sys.argv[:1]);window=Window()
    window.show();return app.exec()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('xml',nargs='?');args=parser.parse_args()
    return run_gui(args.xml)


if __name__=='__main__':
    sys.exit(main())
