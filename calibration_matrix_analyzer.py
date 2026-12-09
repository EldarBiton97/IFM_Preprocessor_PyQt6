"""Standalone two-chip AdvaPIX Timepix3 calibration XML analyzer (PyQt6).

Run: python calibration_matrix_analyzer.py [optional_calibration.xml]
Dependencies: numpy, matplotlib, PyQt6. Does not modify XML or preprocessor.
Numerical conventions from IFM_Preprocessor_PyQt6/core/calibration.py:
    T(E) = a*E + b - c/(E-t)
    global matrixIdx = chip*65536 + local index (zero based)
    admissibility: finite E > max(0,t); prefer plus-square-root expression.
The XML order and float64 byte interpretation match the preprocessor; physical
correspondence and calibration accuracy require independent validation.
Plot settings are independent for each tab and retained across redraws during
the current session. Editing figure dimensions automatically enables fixed-size
on-screen display; uncheck it to fit the window again. Figure dimensions and
DPI apply to both save buttons.
The constrained layout engine is retained to avoid colorbar/toolbar conflicts.
Calibration outlier analysis uses adjustable per-chip slope and full-curve criteria.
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
    coeff = np.stack([a[:N_PIXELS] for a in arrays])
    meta = dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest(), tag_lengths=layout,
                total_per_coefficient=lengths[0], warnings=warnings, byte_order=sys.byteorder)
    # Report actual XML parents, not inferred sensor serial numbers. This does
    # not alter concatenation or prove physical raw-packet index correspondence.
    parents = {child: parent for parent in root.iter() for child in parent}
    meta['coefficient_sources'] = {name: [parents[tag].tag for tag in root.findall('.//calib'+name)] for name in NAMES}
    meta['xml_layout'] = {k: root.findtext('Layout/'+k) for k in ('Angles','Chips','Width','Height')}
    meta['xml_chip_settings'] = [{ 'xml_section': node.tag, **{k: node.findtext(k) for k in
        ('SensorType','SensorThickness','SensorPitch','Threshold','ThresholdCalibCoeffA','ThresholdCalibCoeffB') }}
        for node in root.iter() if node.find('caliba') is not None]
    meta['coefficient_audit'] = coefficient_audit(coeff)
    return coeff, meta



def coefficient_audit(coeff, anchor_keV=5.0, tolerance_counts=1e-9):
    """Read-only check of the candidate T(5 keV)=0 constraint.

    Counts all finite admissible nonlinear curves; c=0 is kept separate.
    Anchor is a hypothesis, not the measured hardware threshold.
    """
    a,b,c,t=coeff
    finite=np.all(np.isfinite(coeff),axis=0)
    nonlinear=finite & (c!=0)
    admissible=nonlinear & (anchor_keV>np.maximum(0,t))
    with np.errstate(all='ignore'):
        response=a*anchor_keV+b-c/(anchor_keV-t)
    evaluated=admissible & np.isfinite(response)
    matches=evaluated & (np.abs(response)<=tolerance_counts)
    groups={}
    for label,sl in [('all',slice(None)),('chip0',slice(0,CHIP_PIXELS)),('chip1',slice(CHIP_PIXELS,None))]:
        groups[label]=dict(pixel_count=int(c[sl].size), c_equal_0=int(np.count_nonzero(c[sl]==0)),
            c_equal_5=int(np.count_nonzero(c[sl]==5)), t_equal_0=int(np.count_nonzero(t[sl]==0)),
            nonlinear_pixels=int(nonlinear[sl].sum()), anchor_evaluated=int(evaluated[sl].sum()),
            anchor_matches=int(matches[sl].sum()), anchor_mismatches=int((evaluated[sl]&~matches[sl]).sum()),
            anchor_not_evaluated=int((nonlinear[sl]&~evaluated[sl]).sum()))
    return dict(anchor_keV=anchor_keV,tolerance_counts=tolerance_counts,groups=groups,
                interpretation='T(anchor)=0 is an algebraic consistency check, not a hardware threshold measurement.')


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


def density_grid(x_min, x_max, x_step, y_min, y_max, y_step):
    """Uniform sample locations on x; bins on y (last bin may be shorter)."""
    if not all(np.isfinite([x_min,x_max,x_step,y_min,y_max,y_step])) or x_step<=0 or y_step<=0 or x_max<=x_min or y_max<=y_min:
        raise ValueError('Use finite increasing axis ranges and positive steps.')
    nx=int(np.floor((x_max-x_min)/x_step+1e-10))+1
    ny=int(np.ceil((y_max-y_min)/y_step-1e-10))
    if nx<2 or ny<1 or nx>2001 or ny>2000 or nx*ny>2_000_000:
        raise ValueError('Use at least two horizontal samples, at most 2001 samples and 2000 vertical bins, and at most 2 million cells per panel.')
    x=x_min+x_step*np.arange(nx)
    xe=x_min+x_step*(np.arange(nx+1)-.5)
    ye=y_min+y_step*np.arange(ny+1);ye[-1]=y_max
    return x,xe,ye


def curve_density(coeff, x, y_edges, mode='forward', linear='all', nonnegative=True, statistics=False):
    """Count every physical pixel once per horizontal sample, never hit weighted.

    Counts use [left,right) bins, including the final right edge. In forward
    mode only the preprocessor's E > max(0,t) domain is used. In inverse mode
    use its selected root, for positive ToT only. No fallback is applied.
    Exclusions partition each column; overlays describe valid values before
    vertical display clipping. Memory scales with pixels + histogram, not
    pixels times number of horizontal samples.
    """
    coeff=np.asarray(coeff,dtype=float); x=np.asarray(x,dtype=float); y_edges=np.asarray(y_edges,dtype=float)
    if coeff.ndim!=2 or coeff.shape[0]!=4 or mode not in ('forward','inverse') or linear not in ('all','exclude','only'):
        raise ValueError('Invalid coefficient shape, mode or linear filter.')
    if x.ndim!=1 or y_edges.ndim!=1 or len(y_edges)<2 or not np.all(np.isfinite(x)) or not np.all(np.isfinite(y_edges)) or np.any(np.diff(y_edges)<=0):
        raise ValueError('Invalid density sample or bin grid.')
    keep=np.ones(coeff.shape[1],dtype=bool) if linear=='all' else (coeff[2]!=0 if linear=='exclude' else coeff[2]==0)
    coeff=coeff[:,keep]; n=coeff.shape[1]; finite=np.all(np.isfinite(coeff),axis=0)
    good_coeff=coeff[:,finite]; a,b,c,t=good_coeff
    hist=np.zeros((len(y_edges)-1,len(x)),dtype=np.int64)
    excluded=np.zeros((4,len(x)),dtype=np.int64) # invalid coefficient, domain/invalid response, negative, outside y
    excluded[0,:]=n-int(finite.sum())
    overlays={k:np.full(len(x),np.nan) for k in ('mean','median','p005','p025','p16','p84','p975','p995')} if statistics else {}
    for j,u in enumerate(x):
        if mode=='forward':
            v=forward(good_coeff,u); valid=(u>np.maximum(0,t))&np.isfinite(v)
        else:
            v=invert(good_coeff,u)['selected'];valid=np.isfinite(v)
        excluded[1,j]=len(v)-int(valid.sum());v=v[valid]
        if mode=='forward' and nonnegative:
            keep_positive=v>=0;excluded[2,j]=len(v)-int(keep_positive.sum());v=v[keep_positive]
        if statistics and v.size:
            overlays['mean'][j]=v.mean()
            for name,value in zip(('p005','p025','p16','median','p84','p975','p995'),np.percentile(v,[.5,2.5,16,50,84,97.5,99.5])):
                overlays[name][j]=value
        # bincount avoids sorting the full pixel population for each column.
        inside=(v>=y_edges[0])&(v<=y_edges[-1]);w=v[inside]
        bins=np.searchsorted(y_edges,w,side='right')-1
        bins=np.minimum(bins,len(y_edges)-2)
        hist[:,j]=np.bincount(bins,minlength=len(y_edges)-1)
        excluded[3,j]=len(v)-len(w)
    return dict(counts=hist,excluded=excluded,selected_pixels=n,filtered_pixels=int(keep.size-n),overlays=overlays)


def draw_density_figure(fig, panels, x, x_edges, y_edges, mode, log, normalized, overlay_flags, threshold, reference, markers=True, axes_factory=None):
    """Draw one or two panels with a common color scale; independently testable."""
    from matplotlib.colors import Normalize, LogNorm
    if axes_factory is None:
        fig.clear();axes=fig.subplots(1,len(panels),squeeze=False,sharex=True,sharey=True).ravel()
    else:
        axes=axes_factory(1,len(panels))
    data=[p['counts'].astype(float)/(p['selected_pixels'] or 1)*100 if normalized else p['counts'] for _,p in panels]
    maxv=max((float(d.max()) for d in data),default=0.)
    minv=min((float(d[d>0].min()) for d in data if np.any(d>0)),default=1.)
    norm=LogNorm(vmin=minv,vmax=max(maxv,minv*1.01)) if log else Normalize(vmin=0,vmax=max(maxv,1e-12))
    # Zero cells are distinct from any nonzero count on a log scale.
    for ax,(label,p),d in zip(axes,panels,data):
        ax.set_facecolor('#f0f0f0')
        mesh=ax.pcolormesh(x_edges,y_edges,np.ma.masked_equal(d,0),shading='flat',cmap='viridis',norm=norm,rasterized=True)
        s=p['overlays']
        if s:
            for flag,lo,hi,style in [('99%','p005','p995',':'),('95%','p025','p975','--'),('68%','p16','p84','-.')]:
                if flag in overlay_flags:
                    ax.plot(x,s[lo],color='#e36b42',ls=style,lw=1,label=flag+' interval');ax.plot(x,s[hi],color='#e36b42',ls=style,lw=1)
            if 'mean' in overlay_flags:ax.plot(x,s['mean'],color='white',lw=1.4,ls='--',label='Mean',path_effects=_density_outline())
            if 'median' in overlay_flags:ax.plot(x,s['median'],color='white',lw=1.3,label='Median',path_effects=_density_outline())
        if markers:
            for v,label0,color in [(threshold,'Nominal threshold','#c47b20'),(reference,'Reference energy','#c34c4c')]:
                edges=x_edges if mode=='forward' else y_edges
                if edges[0]<=v<=edges[-1]:
                    (ax.axvline if mode=='forward' else ax.axhline)(v,color=color,ls='--',lw=1.1,label=label0)
        ax.set(title=f'{label} | {p["selected_pixels"]:,} selected pixels',xlabel='Energy (keV)' if mode=='forward' else 'ToT (counts)',ylabel='Predicted ToT (counts)' if mode=='forward' else 'Selected energy (keV)',xlim=(x_edges[0],x_edges[-1]),ylim=(y_edges[0],y_edges[-1]))
        if ax.get_legend_handles_labels()[0]:ax.legend(fontsize=8,loc='upper left',framealpha=.9)
    cb=fig.colorbar(mesh,ax=list(axes),shrink=.86)
    cb.set_label('% of selected physical pixels / bin' if normalized else 'Physical pixels / bin')
    fig.suptitle(('Forward' if mode=='forward' else 'Inverse')+' calibration curve density | one contribution per pixel per horizontal sample')
    return axes


def _density_outline():
    from matplotlib.patheffects import withStroke
    return [withStroke(linewidth=2.6,foreground='#222222')]


def plot_defaults():
    """Presentation-only settings, independent of calibration data."""
    return dict(width=10., height=7., fixed_canvas=False, dpi=200,
                transparent=False, crop=False, columns=0, order='',
                figure_title=None, font_family='', title_size=12.,
                figure_title_size=14., label_size=10., tick_size=9.,
                legend_size=8., colorbar_label_size=10., colorbar_tick_size=9.,
                w_pad=.04, h_pad=.04, wspace=.02, hspace=.02,
                left=0., right=0., bottom=0., top=0.,
                figure_color='', axes_color='', axes={}, colorbars={})


def plot_axis_defaults():
    return dict(title=None, xlabel=None, ylabel=None, xscale='Auto', yscale='Auto',
                xmin='', xmax='', ymin='', ymax='', grid='Auto',
                legend='Auto', legend_loc='Auto', legend_title=None,
                legend_columns=1, legend_frame=True, legend_alpha=0.9,
                title_size=0., xlabel_size=0., ylabel_size=0., xtick_size=0., ytick_size=0., legend_size=0.,
                xrotation=0., yrotation=0., linewidth=0., markersize=0., alpha=-1., series={})


def plot_subplot_axes(fig, settings, nrows, ncols, count=None):
    """Create axes in scientific/semantic order, positioned in requested visual order.

    Never change layout engine after colorbars exist. Colorbars are created by the
    existing plotting routines, after these axes have been created.
    """
    n = nrows*ncols if count is None else count
    cols = settings['columns'] or ncols
    cols = max(1, min(n, cols))
    rows = (n+cols-1)//cols if settings['columns'] else nrows
    try:
        order = [int(v.strip())-1 for v in settings['order'].split(',') if v.strip()]
    except ValueError:
        order = []
    if sorted(order) != list(range(n)):
        order = list(range(n))  # e.g. density scope changed from two panels to one
    fig.clear()
    grid = fig.add_gridspec(rows, cols)
    axes = [None]*n
    for slot, idx in enumerate(order):
        axes[idx] = fig.add_subplot(grid[slot//cols, slot%cols])
    return np.asarray(axes, dtype=object)


def plot_apply_style(fig, axes, settings):
    """Apply visual overrides after the original plot artists have been built."""
    from matplotlib import colormaps
    from matplotlib.colors import LogNorm, ListedColormap
    engine = fig.get_layout_engine()
    if engine is not None:
        engine.set(w_pad=settings['w_pad'], h_pad=settings['h_pad'],
                   wspace=settings['wspace'], hspace=settings['hspace'],
                   rect=(settings['left'], settings['bottom'],
                         1-settings['left']-settings['right'],
                         1-settings['bottom']-settings['top']))
    # Preserve plot-specific defaults unless explicitly overridden.
    fig.set_facecolor(settings['figure_color'] or 'white')
    if settings['figure_title'] is not None:
        fig.suptitle(settings['figure_title'])
    if fig._suptitle is not None:
        fig._suptitle.set_fontsize(settings['figure_title_size'])
    notices=[]
    for i, ax in enumerate(axes):
        cfg=plot_axis_defaults() | settings['axes'].get(i,{})
        for field,setter in [('title',ax.set_title),('xlabel',ax.set_xlabel),('ylabel',ax.set_ylabel)]:
            if cfg[field] is not None: setter(cfg[field])
        ax.title.set_fontsize(cfg['title_size'] or settings['title_size'])
        ax.xaxis.label.set_fontsize(cfg['xlabel_size'] or settings['label_size']);ax.yaxis.label.set_fontsize(cfg['ylabel_size'] or settings['label_size'])
        ax.tick_params(axis='x',which='both',labelsize=cfg['xtick_size'] or settings['tick_size'],labelrotation=cfg['xrotation'])
        ax.tick_params(axis='y',which='both',labelsize=cfg['ytick_size'] or settings['tick_size'],labelrotation=cfg['yrotation'])
        ax.xaxis.get_offset_text().set_fontsize(cfg['xtick_size'] or settings['tick_size']);ax.yaxis.get_offset_text().set_fontsize(cfg['ytick_size'] or settings['tick_size'])
        if settings['axes_color']:ax.set_facecolor(settings['axes_color'])
        for d in ('x','y'):
            scale=cfg[d+'scale']; lo=cfg[d+'min'];hi=cfg[d+'max']
            try:
                if scale!='Auto':getattr(ax,'set_'+d+'scale')(scale.lower())
                if lo!='' or hi!='':
                    a,b=getattr(ax,'get_'+d+'lim')()
                    a=float(lo) if lo!='' else a;b=float(hi) if hi!='' else b
                    if getattr(ax,'get_'+d+'scale')()=='log' and (a<=0 or b<=0):
                        raise ValueError('logarithmic axis limits must be positive')
                    if not np.isfinite([a,b]).all() or a>=b:raise ValueError('limits must be finite and increasing')
                    getattr(ax,'set_'+d+'lim')(a,b)
            except Exception as exc:notices.append(f'Panel {i+1}, {d}-axis: {exc}')
        if cfg['grid']!='Auto':ax.grid(cfg['grid']=='On',alpha=.25)
        handles,labels=ax.get_legend_handles_labels()
        old=ax.get_legend();had_legend=old is not None
        if cfg['linewidth']>0 or cfg['markersize']>0 or cfg['alpha']>=0:
            for artist in [*ax.lines,*ax.patches,*ax.collections]:
                # Leave image/color-mapped collections alone; style ordinary lines, patches and scatter.
                if getattr(artist,'colorbar',None) is not None:continue
                if cfg['linewidth']>0 and hasattr(artist,'set_linewidth'):artist.set_linewidth(cfg['linewidth'])
                if cfg['markersize']>0:
                    if hasattr(artist,'set_markersize'):artist.set_markersize(cfg['markersize'])
                    elif hasattr(artist,'set_sizes'):artist.set_sizes([cfg['markersize']**2])
                if cfg['alpha']>=0:artist.set_alpha(cfg['alpha'])
        shown=[];shown_labels=[]
        for h,l in zip(handles,labels):
            style=cfg['series'].get(l,{})
            if style.get('color'):
                if hasattr(h,'set_color'):h.set_color(style['color'])
                elif hasattr(h,'set_edgecolor'):h.set_edgecolor(style['color'])
            if style.get('visible',True):shown.append(h);shown_labels.append(style.get('label') if style.get('label') is not None else l)
        if cfg['legend']=='Hide':
            if old is not None:old.remove()
        elif shown and (cfg['legend']=='Show' or had_legend):
            # Default legend position is retained, except 'best' is deliberately avoided.
            loc=cfg['legend_loc'];loc=({'Auto': 'upper right'}.get(loc,loc)) if old is None else (old._loc if loc=='Auto' and old._loc!=0 else 'upper right' if loc=='Auto' else loc)
            title=cfg['legend_title'] if cfg['legend_title'] is not None else (old.get_title().get_text() if old else '')
            if old is not None:old.remove()
            ax.legend(shown,shown_labels,loc=loc,fontsize=cfg['legend_size'] or settings['legend_size'],
                      title=title,title_fontsize=cfg['legend_size'] or settings['legend_size'],ncols=cfg['legend_columns'],
                      frameon=cfg['legend_frame'],framealpha=cfg['legend_alpha'])
        elif old is not None:old.remove()
    colorbars=[getattr(a,'_colorbar',None) for a in fig.axes if a not in axes]
    for i,cb in enumerate(c for c in colorbars if c is not None):
        cfg=settings['colorbars'].get(i,{})
        if cfg.get('label') is not None:cb.set_label(cfg['label'])
        cb.ax.xaxis.label.set_fontsize(settings['colorbar_label_size']);cb.ax.yaxis.label.set_fontsize(settings['colorbar_label_size'])
        cb.ax.tick_params(which='both',labelsize=settings['colorbar_tick_size'])
        cb.ax.xaxis.get_offset_text().set_fontsize(settings['colorbar_tick_size']);cb.ax.yaxis.get_offset_text().set_fontsize(settings['colorbar_tick_size'])
        # Binary diagnostic maps retain their exact false/true color convention.
        if not isinstance(cb.mappable.cmap,ListedColormap) or cb.mappable.cmap.N!=2:
            if cfg.get('cmap'):cb.mappable.set_cmap(colormaps[cfg['cmap']])
            if cfg.get('vmin','')!='' or cfg.get('vmax','')!='':
                try:
                    lo,hi=cb.mappable.get_clim();lo=float(cfg['vmin']) if cfg.get('vmin','')!='' else lo;hi=float(cfg['vmax']) if cfg.get('vmax','')!='' else hi
                    if not np.isfinite([lo,hi]).all() or lo>=hi or (isinstance(cb.norm,LogNorm) and lo<=0):raise ValueError('invalid color limits for this normalization')
                    # Density panels share the same Normalize instance, so range edits apply to both.
                    cb.mappable.set_clim(lo,hi)
                except Exception as exc:notices.append(f'Colorbar {i+1}: {exc}')
            # Keep shared density panel colormaps identical.
            for a in axes:
                for m in [*a.images,*a.collections]:
                    if m is not cb.mappable and getattr(m,'norm',None) is cb.norm:m.set_cmap(cb.mappable.cmap)
    if settings['font_family']:
        from matplotlib.text import Text
        for artist in fig.findobj(match=Text):artist.set_fontfamily(settings['font_family'])
    return notices



def analyze_outliers(coeff, reference, x, low, high, z_limit, rms_limit, method):
    """Compare physical pixels against their own chip; no hit weighting.

    RMS uses all sampled energies, with finite, admissible forward values
    (including negative predicted ToT). Incomplete coverage is flagged
    separately rather than silently averaging over different energy ranges.
    """
    coeff=np.asarray(coeff,float); x=np.asarray(x,float)
    if coeff.shape!=(4,N_PIXELS) or x.ndim!=1 or not len(x) or not np.all(np.isfinite(x)) or np.any(x<0):
        raise ValueError('Invalid calibration array or energy grid.')
    if not (0<low<1<high and z_limit>0 and rms_limit>0 and reference>0 and method in ('relative','mad','rms','any')):
        raise ValueError('Use 0 < low gain < 100% < high gain, and positive MAD/RMS limits and reference.')
    finite=np.all(np.isfinite(coeff),axis=0)
    s=slope(coeff,reference);s=np.where(finite&(reference>np.maximum(0,coeff[3]))&np.isfinite(s),s,np.nan)
    valid=np.isfinite(s)&(s>0)
    inv=np.full(N_PIXELS,np.nan);np.divide(1,s,out=inv,where=valid)
    relative=np.full(N_PIXELS,np.nan);z=np.full(N_PIXELS,np.nan);rms=np.full(N_PIXELS,np.nan)
    coverage=np.zeros(N_PIXELS,dtype=np.int32); baselines=[]
    for chip in range(2):
        sl=slice(chip*CHIP_PIXELS,(chip+1)*CHIP_PIXELS);q=coeff[:,sl]; v=s[sl]; good=valid[sl]
        med=float(np.median(v[good])) if good.any() else np.nan
        mad=float(np.median(np.abs(v[good]-med))) if good.any() else np.nan
        relative[sl]=np.where(good,v/med,np.nan)
        # MAD=0: no robust scale can be estimated; identical slopes score 0,
        # nonidentical slopes get infinite severity (serialized as null).
        if mad>0:z[sl]=np.where(good,.67448975*(v-med)/mad,np.nan)
        elif mad==0:
            zz=np.zeros(CHIP_PIXELS);zz[v>med]=np.inf;zz[v<med]=-np.inf;zz[~good]=np.nan;z[sl]=zz
        acc=np.zeros(CHIP_PIXELS);count=np.zeros(CHIP_PIXELS,dtype=np.int32)
        for e in x:
            tot=forward(q,e);ok=finite[sl]&(e>np.maximum(0,q[3]))&np.isfinite(tot)
            if ok.any():
                center=np.median(tot[ok]);acc[ok]+=(tot[ok]-center)**2;count[ok]+=1
        complete=count==len(x);rms[sl]=np.where(complete,np.sqrt(acc/len(x)),np.nan);coverage[sl]=count
        baselines.append(dict(chip=chip,median_slope=med,mad_slope=mad))
    flags=dict(low_gain=valid&(relative<low),high_gain=valid&(relative>high),mad_outlier=valid&(np.abs(z)>z_limit),curve_outlier=np.isfinite(rms)&(rms>rms_limit),invalid_slope=~valid,incomplete_curve=coverage<len(x),extreme_gain_below_25pct=valid&(relative<.25),severe_gain_25_to_50pct=valid&(relative>=.25)&(relative<.5))
    relscore=np.maximum((1-relative)/(1-low),(relative-1)/(high-1))
    scores={'relative':relscore,'mad':np.abs(z)/z_limit,'rms':rms/rms_limit}
    selected={'relative':flags['low_gain']|flags['high_gain'],'mad':flags['mad_outlier'],'rms':flags['curve_outlier']}
    if method=='any':
        score=np.max(np.stack([np.where(np.isnan(v),-np.inf,v) for v in scores.values()]),axis=0);score[score==-np.inf]=np.nan
        mask=selected['relative']|selected['mad']|selected['rms']
    else:score=scores[method].copy();mask=selected[method].copy()
    # Always show invalid reference slopes; incomplete RMS is mandatory only
    # when RMS is an active selection criterion.
    mask|=flags['invalid_slope']
    if method in ('rms','any'):mask|=flags['incomplete_curve']
    score[flags['invalid_slope']]=np.inf
    if method in ('rms','any'):score[flags['incomplete_curve']]=np.inf
    ids=np.flatnonzero(mask);ids=ids[np.argsort(-np.nan_to_num(score[ids],nan=-np.inf),kind='stable')]
    return dict(slope=s,energy_per_count=inv,relative_gain=relative,mad_z=z,curve_rms=rms,coverage=coverage,flags=flags,mask=mask,score=score,ids=ids,baselines=baselines)


def outlier_report(result, settings, meta):
    groups={}
    for name,sl in [('all',slice(None)),('chip0',slice(0,CHIP_PIXELS)),('chip1',slice(CHIP_PIXELS,None))]:
        n=len(result['mask'][sl]);count=int(result['mask'][sl].sum())
        groups[name]=dict(pixel_count=n,selected_outliers=count,percent=100*count/n,flags={k:int(v[sl].sum()) for k,v in result['flags'].items()})
    return dict(source=meta,settings=settings,groups=groups,baselines=result['baselines'],interpretation='Physical pixels, not hits. Flags overlap. RMS uses complete admissible energy coverage, including negative forward ToT. MAD=0: differing slopes have infinite score. Energy/count is local inverse derivative, not measured resolution.')


def outlier_columns(coeff,result):
    ids=np.arange(N_PIXELS); coords=coordinates(ids)
    return dict(zip(('global_index','chip','local_index','local_x','local_y','detector_x','detector_y','a','b','c','t','slope_counts_per_keV','keV_per_count','relative_gain','MAD_z','curve_RMS_counts','valid_energy_samples','severity'),(ids,*coords,*coeff,*(result[k] for k in ('slope','energy_per_count','relative_gain','mad_z','curve_rms','coverage','score'))))) | result['flags']


def load_port_rois(path):
    """Read IFM ROI v1: detector coordinates, half-open bounds [x0,x1), [y0,y1)."""
    path=Path(path); raw=path.read_bytes(); payload=json.loads(raw)
    if not isinstance(payload,dict) or payload.get('format')!='IFM port ROIs' or type(payload.get('version')) is not int or payload['version']!=1 or payload.get('geometry')!=[2*SIDE,SIDE]:
        raise ValueError('Expected IFM port ROIs version 1 with geometry [512, 256].')
    if type(payload.get('shared')) is not bool or not isinstance(payload.get('rois'),dict):
        raise ValueError('ROI file must contain shared (boolean) and rois (object).')
    sets={}
    for key in ('out','in'):
        entries=payload['rois'].get(key)
        if not isinstance(entries,list) or len(entries)!=6:
            raise ValueError(f'{key}: expected six port entries.')
        occupied=np.zeros((SIDE,2*SIDE),bool); sets[key]=[]
        for port,bounds in enumerate(entries,1):
            if bounds is None:
                sets[key].append(None);continue
            if not isinstance(bounds,list) or len(bounds)!=4 or any(type(v) is not int for v in bounds):
                raise ValueError(f'{key} Port {port}: expected four integer bounds or null.')
            x0,x1,y0,y1=bounds
            if not (0<=x0<x1<=2*SIDE and 0<=y0<y1<=SIDE):
                raise ValueError(f'{key} Port {port}: bounds outside detector or empty.')
            region=occupied[y0:y1,x0:x1]
            if region.any():raise ValueError(f'{key} Port {port}: overlaps another port.')
            region[:]=True;sets[key].append(list(bounds))
    if payload['shared'] and sets['out']!=sets['in']:
        raise ValueError('Shared ROI sets must be identical.')
    return dict(path=str(path),sha256=hashlib.sha256(raw).hexdigest(),shared=payload['shared'],geometry=[2*SIDE,SIDE],version=1,rois=sets,
                bounds_convention='Zero-based detector coordinates; x0 <= x < x1, y0 <= y < y1.')


def port_membership(roi_meta):
    """One port number per global matrix index for each acquisition state; 0 outside."""
    *_,x,y=coordinates(np.arange(N_PIXELS))
    result={}
    for key,rois in roi_meta['rois'].items():
        labels=np.zeros(N_PIXELS,dtype=np.uint8)
        for i,bounds in enumerate(rois,1):
            if bounds is None:continue
            x0,x1,y0,y1=bounds
            labels[(x>=x0)&(x<x1)&(y>=y0)&(y<y1)]=i
        result[key]=labels
    return result


def port_overlap_report(roi_meta, membership, result):
    """Intersect selected outlier mask with ROI geometry; no photon hit weighting."""
    mask=np.asarray(result['mask'],bool)
    if mask.shape!=(N_PIXELS,):raise ValueError('Invalid outlier mask.')
    chip,local,lx,ly,x,y=coordinates(np.arange(N_PIXELS))
    states={}
    for key,labels in membership.items():
        rows=[]
        for port,bounds in enumerate(roi_meta['rois'][key],1):
            region=labels==port; hits=region&mask; ids=np.flatnonzero(hits)
            n=int(region.sum());count=len(ids)
            rows.append(dict(port=port,bounds=bounds,pixel_count=n,flagged_count=count,percent=100*count/n if n else None,
                chips=[int(v) for v in np.unique(chip[region])],flags={k:int((v&region).sum()) for k,v in result['flags'].items()},
                flagged_pixels=[dict(global_index=int(i),chip=int(chip[i]),local_index=int(local[i]),local_x=int(lx[i]),local_y=int(ly[i]),detector_x=int(x[i]),detector_y=int(y[i])) for i in ids]))
        region=labels>0; n=int(region.sum());count=int((region&mask).sum())
        states[key]=dict(ports=rows,pixel_count=n,flagged_count=count,percent=100*count/n if n else None)
    return dict(source=roi_meta,states=states,interpretation='Physical pixels within half-open detector-coordinate ROIs; flags overlap. Shared in/out regions are not added together. No photon hits or cluster energies are evaluated.')


def draw_port_overlap(fig, roi_meta, membership, result, state, axes_factory=None):
    """Six pixel-resolved views; selected flags only."""
    from matplotlib.patches import Rectangle
    from matplotlib.colors import ListedColormap, BoundaryNorm
    axes=fig.subplots(2,3).ravel() if axes_factory is None else axes_factory(2,3)
    m=detector_map(result['mask']); labels=membership[state]
    cm=ListedColormap(['#e1e5ea','#bd402e']);norm=BoundaryNorm([-.5,.5,1.5],2)
    for port,(ax,bounds) in enumerate(zip(axes,roi_meta['rois'][state]),1):
        if bounds is None:ax.set_title(f'Port {port}: undefined');ax.set_axis_off();continue
        x0,x1,y0,y1=bounds; n=(x1-x0)*(y1-y0);k=int((result['mask']&(labels==port)).sum())
        # Include a narrow surrounding context; outline encloses exactly the ROI pixels.
        xa,xb=max(0,x0-2),min(2*SIDE,x1+2);ya,yb=max(0,y0-2),min(SIDE,y1+2)
        ax.imshow(m[ya:yb,xa:xb],extent=(xa-.5,xb-.5,ya-.5,yb-.5),origin='lower',interpolation='nearest',aspect='equal',cmap=cm,norm=norm)
        ax.add_patch(Rectangle((x0-.5,y0-.5),x1-x0,y1-y0,fill=False,edgecolor='#1768aa',lw=1.8))
        ax.set(title=f'Port {port}: {k}/{n} flagged',xlabel='Detector x',ylabel='Detector y',xticks=np.arange(xa,xb,max(1,(xb-xa)//8)),yticks=np.arange(ya,yb,max(1,(yb-ya)//8)))
        if xa<256<xb:ax.axvline(255.5,color='black',ls='--',lw=.7)
    return axes


def draw_outlier_overview(fig, result, reference, axes_factory=None, rois=None):
    from matplotlib.colors import ListedColormap, BoundaryNorm
    axes=fig.subplots(2,2).ravel() if axes_factory is None else axes_factory(2,2)
    ax,h1,h2,h3=axes
    m=detector_map(result['mask']);cmap=ListedColormap(['#e1e5ea','#bd402e']);im=ax.imshow(m,origin='lower',aspect='equal',interpolation='nearest',cmap=cmap,norm=BoundaryNorm([-.5,.5,1.5],2));ax.axvline(255.5,color='white',ls='--');cb=fig.colorbar(im,ax=ax,shrink=.75,ticks=[0,1]);cb.set_ticklabels(['Not flagged','Flagged']);ax.set(title=f'Selected outliers: {m.sum():,}',xlabel='Detector x',ylabel='Detector y')
    if rois is not None:
        from matplotlib.patches import Rectangle
        for port,bounds in enumerate(rois,1):
            if bounds is None:continue
            x0,x1,y0,y1=bounds
            ax.add_patch(Rectangle((x0-.5,y0-.5),x1-x0,y1-y0,fill=False,edgecolor='#1768aa',lw=1.4))
            ax.annotate(str(port),((x0+x1-1)/2,y1+2),ha='center',fontsize=9,color='#1768aa')
    for a,k,label in [(h1,'slope','Slope (counts/keV)'),(h2,'energy_per_count','Local keV per ToT count'),(h3,'curve_rms','Curve RMS (ToT counts)')]:
        v=result[k];f=v[np.isfinite(v)]
        if f.size:
            lo,hi=float(f.min()),float(f.max());hi=hi if hi>lo else lo+max(.01,abs(lo)*.01)
            edges=np.linspace(lo,hi,121)
            for chip in range(2):
                q=v[chip*CHIP_PIXELS:(chip+1)*CHIP_PIXELS];a.stairs(np.histogram(q[np.isfinite(q)],edges)[0],edges,label=f'Chip {chip}',color=COLORS[chip])
            a.set_yscale('log');a.legend(loc='upper right');a.grid(alpha=.2)
        a.set(xlabel=label,ylabel='Physical pixels / bin',title=f'{label} | {reference:g} keV' if k!='curve_rms' else label)
    return axes



USER_GUIDE_HTML = """
<html><body style="font-size: 11pt; line-height: 1.35;">
<h1>Timepix3 Calibration Matrix Analyzer — User Guide</h1>
<p>This read-only application examines per-pixel energy-calibration coefficients from the detector XML. It does not read .t3p acquisitions, modify the XML, recalibrate pixels, or change photon reconstruction. All population counts refer to physical pixel indices unless explicitly described as pixel-samples. They are not photon-hit counts.</p>
<h2>1. Calibration model and XML</h2>
<p><b>Forward model:</b> T(E) = aE + b − c/(E − t), where E is deposited energy (keV) and T is predicted Time over Threshold (ToT counts). Forward means energy to ToT; inverse means measured ToT to energy.</p>
<table border="1" cellspacing="0" cellpadding="5"><tr><th>XML tag</th><th>Coefficient</th><th>Meaning</th><th>Units</th></tr>
<tr><td>caliba</td><td>a</td><td>Asymptotic linear gain</td><td>counts/keV</td></tr>
<tr><td>calibb</td><td>b</td><td>Linear offset (not T at E=0)</td><td>counts</td></tr>
<tr><td>calibc</td><td>c</td><td>Nonlinear term strength</td><td>counts·keV</td></tr>
<tr><td>calibt</td><td>t</td><td>Pole/asymptote location when c ≠ 0</td><td>keV</td></tr></table>
<p><b>t is not the discriminator threshold.</b> For c ≠ 0 the model diverges at E=t. The extrapolated energy E0 satisfying T(E0)=0 is a different quantity; the actual hardware discriminator threshold is another. For a positive gain and c&gt;0, the physical branch is increasing for E&gt;max(0,t). If a calibration is constrained to T(5 keV)=0, then t=5−c/(5a+b), when the denominator is nonzero. This permits varying t and fixed c. A common anchor is evidence of a model constraint, not a measurement of the hardware threshold. When c=0 the model is linear away from E=t, and there is no genuine pole. The legacy quadratic can nevertheless contain an extraneous root at t.</p>
<p>The inverse uses A=a, B=b−at−T, C=Tt−bt−c and roots (−B ± √(B²−4AC))/(2A). To mirror the preprocessor, a finite root strictly greater than max(0,t) is admissible; the plus-square-root expression is tried first. Mathematical admissibility is not proof of physical accuracy. The code deliberately preserves this policy, even for exceptional linear pixels. ToT=0 is evaluated only for the explicit zero-ToT extrapolation diagnostic.</p>
<p>XML arrays are Base64-decoded as float64 and concatenated in document order for each exact tag, matching the preprocessor. Global index g=chip×65536+local index; local x=local index//256 and local y=local index%256. Chip 0 display (x,y)=(local x,255−local y); Chip 1 display (x,y)=(511−local x,local y). The maps are 512×256. The physical correspondence between the XML blocks and actual raw packet indices still needs independent confirmation. One-based global numbering is a display option, not a change in array indexing.</p>
<h2>2. Global controls and exports</h2>
<p>Open calibration XML loads the coefficients. Threshold (keV) is a user-entered nominal hardware threshold, not t; Reference (keV) sets the energy used in response diagnostics; Probe ToT is a hypothetical positive ToT value, not measured data. Scope selects chips for the regular plots. Pixel axis changes coefficient-index labels. Bins controls coefficient histogram resolution. Robust plot limits (1–99%) clips displayed histogram ranges and map colors; outside counts are shown on histograms. Click Refresh / recompute to apply these controls. Density and outlier tabs have separate computation controls.</p>
<p>Export JSON report saves provenance (including XML hash), settings, statistics and flags. Export pixel CSV saves every physical pixel's coordinates, coefficients and derived quantities. Save current plot writes PNG/PDF/SVG using the plot's export settings. Outlier exports are in the ranked table tab.</p>
<h2>3. Summary / diagnostics</h2>
<p>Shows file hash, tag lengths, XML source sections, coefficient mapping and an algebraic 5 keV zero-ToT anchor check (absolute residual tolerance 10⁻⁹ counts). The check evaluates finite, admissible nonlinear curves; linear curves are counted separately. Source XML threshold settings are recorded as raw fields, not substituted for a threshold in keV. The main tables give counts for both chips and all pixels, and finite-value min, P01, median, mean, population standard deviation, P99 and max for each quantity. Root flags describe the selected hypothetical ToT only; flags overlap.</p>
<h2>4. Coefficients vs pixel</h2>
<p>Four scatter plots show a, b, c and t versus physical pixel index, all finite values included. Global numbering reveals the chip boundary; local numbering overlays corresponding index ranges. Look for outliers, trends and chip discontinuities. No photons are counted here.</p>
<h2>5. Coefficient histograms</h2>
<p>Four histograms show the distributions of a, b, c and t. The y-axis counts physical pixels per bin, not probability density. Chip curves share bin edges. Robust limits can omit extreme values from the visible histogram; the legend gives the omitted finite counts. Coefficients may be correlated, so their separate distributions cannot establish calibration accuracy.</p>
<h2>6. Coefficient maps</h2>
<p>Four 2D images display a, b, c and t at detector coordinates. Each colorbar uses its coefficient's units. The chip boundary is at x=255.5. These maps reveal rows, columns, spatial trends and unusual pixels; they do not show illumination or photon counts.</p>
<h2>7. Response maps</h2>
<ul><li><b>threshold_tot:</b> predicted T at the entered nominal threshold. Not a measured discriminator response.</li><li><b>reference_tot:</b> predicted T at the reference energy.</li><li><b>reference_slope:</b> dT/dE=a+c/(E−t)² at the reference energy. Lower positive slope gives coarser local energy quantization.</li><li><b>selected_energy:</b> inverse-calibration energy at the probe ToT, using the preprocessor's root policy.</li></ul>
<p>Invalid or inadmissible quantities are masked. The inverse slope 1/(dT/dE) is a local approximation in keV/count, not the total measured energy resolution.</p>
<h2>8. Diagnostic maps</h2>
<p>Select a flag to display its locations and count within the selected scope. False/True identifies whether the stated condition is met. Coefficient flags: nonfinite coefficients, zero/negative a, zero/negative c. Domain flags: threshold/reference not above max(0,t). Response flags: nonpositive predicted threshold ToT or reference slope. Inversion flags: failed selected energy, energy below nominal threshold, negative/nonfinite discriminant, nonfinite roots, both positive roots, both admissible roots, distinct admissible roots, neither admissible root, and repeated root. Root flags are evaluated at the chosen probe ToT, not all possible counts. For c=0, rounding of the extraneous root at t may produce apparent ambiguity.</p>
<h2>9. Individual pixel curves</h2>
<p>Enter a global pixel index. The header gives its coefficients, local index and coordinates, and the two roots at the probe ToT. Four plots:</p>
<ul><li><b>Forward calibration curve:</b> T(E) on the accepted domain and the other branch, with t, threshold, reference and probe markers and root positions. For c=0, the t marker is only a solver boundary, not a true asymptote.</li><li><b>Inverse:</b> both quadratic roots and the selected energy versus integer ToT; the threshold is marked.</li><li><b>Forward slope:</b> dT/dE versus E on the accepted domain, using a symmetric-log scale to expose large slopes.</li><li><b>Numerical inversion residual:</b> T(Eselected)−T, in counts. Near-zero residual verifies mathematical inversion only, not the physical calibration error.</li></ul>
<h2>10. Calibration curve density</h2>
<p>Forward mode samples energy and histograms all eligible pixels' predicted ToT; inverse mode samples ToT and histograms selected energies. Each physical pixel contributes at most once per horizontal sample. Colors count pixels per bin or the percentage of the selected population (including excluded responses in the denominator). Side-by-side chips share one color scale. Choose chip scope, all/c=0/nonlinear calibrations, sampling range and step, vertical range and bin width, linear/log colors, and optional mean, median and central 68%, 95%, 99% percentile bands. These are population intervals, not confidence intervals. Overlays use valid responses before vertical clipping. Negative ToT can be excluded in forward mode. Click Compute density to apply controls. Exclusions are pixel-samples, not unique pixels. Density describes the calibration model, not an experimental energy spectrum.</p>
<h2>11. Calibration outliers</h2>
<p>Click Analyze outliers. Both chips are analyzed separately against their own medians; adjustable criteria are diagnostic choices, not manufacturer acceptance limits.</p>
<ul><li><b>Relative gain:</b> slope at the reference energy divided by the median valid positive slope of its chip. Defaults: below 80% or above 120%. Below 25% and 25–50% are additional low-gain flags.</li><li><b>Robust MAD z-score:</b> 0.67449×(slope−median)/MAD; default |z|&gt;3.5. MAD is the median absolute deviation. If MAD is zero, equal slopes score zero and other valid slopes have infinite magnitude.</li><li><b>Full curve RMS:</b> RMS ToT deviation from the per-energy chip median, over all sampled energies, including finite negative predicted ToT. Default &gt;3 counts. Incomplete coverage is flagged rather than averaging over unequal energy ranges.</li><li><b>Any of the three:</b> union of the criteria; invalid reference slope is always flagged, and incomplete coverage is flagged when RMS is active. Counts overlap.</li></ul>
<p><b>Outlier map / distributions:</b> binary selected-outlier locations, slope histogram, local keV/count histogram and curve RMS histogram (per-chip counts, logarithmic y-axis). <b>Sensitivity maps:</b> slope, inverse slope, relative gain and curve RMS at detector coordinates. <b>Typical vs flagged density:</b> forward density of unflagged and flagged populations with common color scale; absolute counts or percentages of each group. <b>Ranked pixel table:</b> all flagged indices, coordinates, coefficients, slope, sensitivity, relative gain, z-score, RMS, coverage, severity and flags. Sort columns; double-click a row or use Inspect selected pixel. Export flagged CSV or JSON; the latter includes analysis settings, XML hash and flagged rows. A flag is not proof of a defective pixel, and the analyzer never removes pixels from experimental data.</p>
<h2>IFM port overlap</h2>
<p>In Calibration outliers, open the Port overlap subtab and load the IFM port ROIs JSON. Bounds are zero-based detector coordinates [x0,x1), [y0,y1): upper bounds excluded. Select object-in or object-out; shared regions are identical and must not be counted twice. Run Analyze outliers to intersect the selected outlier mask with each region. The six maps show flagged pixels in red, a blue ROI outline and a two-pixel surrounding context. The counts refer only to pixels inside the blue rectangle. The overview map also shows the port outlines. The ranked pixel table and flagged exports gain port_out and port_in columns (0 means outside all defined ROIs). JSON includes both ROI sets, per-port counts and matching coordinates. This is a spatial comparison, not a measured fraction of photon hits or affected clusters. Geometry uses the existing preprocessor mapping; physical chip assignment has not been independently verified.</p>
<h2>12. Plot settings and practical workflow</h2>
<p>Use Plot settings… on each graphical view after plotting. Set figure dimensions, fixed on-screen size (scrollable) or fit to window, panel order and columns, spacing and margins, title, per-panel labels, fonts, limits, scales, grid, series styling, legend and colorbar options. Export dimensions, DPI and tight cropping can be chosen independently of the display. Restore Defaults resets that view. Settings persist during the current session, not across application restarts. The toolbar retains navigation and saving; the incompatible tight-layout tool is intentionally omitted.</p>
<p>Suggested workflow: load XML; review Summary and coefficient plots; compare chips and inspect individual anomalies; compute forward density; run outlier analysis; export JSON and flagged pixel coordinates. Then compare against measured raw ToT, hit maps and known-energy reference data. A mathematically consistent response alone cannot establish absolute energy accuracy, chip assignment, or the contribution of flagged pixels to the measured spectrum.</p>
<p>Reference: ADVACAM Wiki, File types (calibration files) and TraX Engine CLI (energy calibration); the implemented model follows the existing IFM preprocessor.</p>
</body></html>
"""


def run_gui(initial_xml=None):
    # Lazy GUI imports keep the numerical functions independently testable.
    from PyQt6.QtCore import Qt, QThread, QAbstractTableModel, QModelIndex, QSortFilterProxyModel
    from PyQt6.QtGui import QFontDatabase
    from PyQt6.QtWidgets import (QApplication,QMainWindow,QWidget,QVBoxLayout,QHBoxLayout,
        QLabel,QPushButton,QComboBox,QSpinBox,QDoubleSpinBox,QTabWidget,QFileDialog,
        QMessageBox,QPlainTextEdit,QCheckBox,QFormLayout,QScrollArea,QLineEdit,
        QDialog,QDialogButtonBox,QSizePolicy,QFontDialog,QTableView,QTextBrowser)
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
    from matplotlib.colors import ListedColormap

    class SafeNavigationToolbar(NavigationToolbar2QT):
        # The subplot dialog calls subplots_adjust/tight_layout, incompatible
        # with constrained-layout figures that already contain colorbars.
        toolitems = tuple(item for item in NavigationToolbar2QT.toolitems
                          if item[3] != 'configure_subplots')

        def configure_subplots(self):
            # Also guard direct calls from integrations or future shortcuts.
            return

        def save_figure(self,*args):
            # Use the same export dimensions/DPI as the application's Save button.
            self.parent().save_dialog()

    class DensityWorker(QThread):
        """Compute arrays only; Matplotlib and Qt widgets stay on the GUI thread."""
        def __init__(self, coeff, groups, x, y_edges, mode, linear, nonnegative, statistics, parent):
            super().__init__(parent)
            self.args = (coeff, groups, x, y_edges, mode, linear, nonnegative, statistics)
            self.panels = None
            self.error = None

        def run(self):
            coeff, groups, x, y_edges, mode, linear, nonnegative, statistics = self.args
            try:
                self.panels = [(name, curve_density(coeff[:, sl], x, y_edges, mode,
                                                     linear, nonnegative, statistics))
                               for name, sl in groups]
            except Exception as exc:
                self.error = str(exc)

    class OutlierWorker(QThread):
        def __init__(self,coeff,settings,parent):
            super().__init__(parent);self.coeff=coeff;self.settings=settings;self.result=None;self.panels=None;self.error=None
        def run(self):
            try:
                s=self.settings;x,xe,ye=density_grid(*s['grid'])
                self.result=analyze_outliers(self.coeff,s['reference_keV'],x,s['low_fraction'],s['high_fraction'],s['mad_limit'],s['rms_limit_counts'],s['method'])
                mask=self.result['mask'];self.panels=[]
                for label,keep in [('Not flagged',~mask),('Flagged',mask)]:
                    self.panels.append((label,curve_density(self.coeff[:,keep],x,ye,'forward','all',True,False)))
                self.grid=(x,xe,ye)
            except Exception as exc:self.error=str(exc)

    class OutlierTable(QAbstractTableModel):
        def __init__(self,columns,ids,parent=None):
            super().__init__(parent);self.columns=columns;self.names=list(columns);self.ids=ids
        def rowCount(self,parent=QModelIndex()):return 0 if parent.isValid() else len(self.ids)
        def columnCount(self,parent=QModelIndex()):return 0 if parent.isValid() else len(self.names)
        def headerData(self,section,orientation,role=Qt.ItemDataRole.DisplayRole):
            if role==Qt.ItemDataRole.DisplayRole:
                return self.names[section] if orientation==Qt.Orientation.Horizontal else str(section+1)
        def data(self,index,role=Qt.ItemDataRole.DisplayRole):
            if not index.isValid():return None
            v=self.columns[self.names[index.column()]][self.ids[index.row()]].item()
            if role==Qt.ItemDataRole.UserRole:return float(v) if np.isfinite(v) else (-1e300 if np.isnan(v) else (1e300 if v>0 else -1e300))
            if role==Qt.ItemDataRole.DisplayRole:
                if isinstance(v,bool):return 'Yes' if v else 'No'
                if isinstance(v,int):return str(v)
                return f'{v:.7g}'
            return None

    class PlotSettingsDialog(QDialog):
        """One editor per figure; changes are applied only on confirmation."""
        def __init__(self, plot):
            import copy
            super().__init__(plot);self.plot=plot;self.settings=copy.deepcopy(plot.settings)
            self.setWindowTitle('Plot settings');self.resize(710,760)
            layout=QVBoxLayout(self);layout.addWidget(QLabel('Presentation only — does not modify calibration values or histogram bins. Blank limits use the original plot limits.'))
            self.tabs=QTabWidget();layout.addWidget(self.tabs,1);self.readers=[]
            f=self.page('Figure / layout');s=self.settings
            width=self.number(f,s,'width','Figure width (inches)',2,40,2)
            height=self.number(f,s,'height','Figure height (inches)',2,40,2)
            fixed=self.check(f,s,'fixed_canvas','Use these dimensions on screen (scrollable)')
            # Changing either dimension should visibly resize the figure by default.
            # The user can explicitly uncheck the option to keep fit-to-window.
            width.valueChanged.connect(lambda _:fixed.setChecked(True))
            height.valueChanged.connect(lambda _:fixed.setChecked(True))
            hint=QLabel('Changing width or height enables fixed-size display automatically. '
                        'Uncheck to fit the available window instead. Export always uses '
                        'the specified inches and export DPI.');hint.setWordWrap(True);f.addRow(hint)
            self.number(f,s,'columns','Subplot columns (0 = original)',0,max(4,len(plot.data_axes)),0)
            if s['order'] and len(s['order'].split(','))!=len(plot.data_axes):s['order']=''
            self.entry(f,s,'order','Panel order (e.g. 3,1,4,2; blank = original)')
            self.override(f,s,'figure_title','Figure title',plot.fig._suptitle.get_text() if plot.fig._suptitle else '')
            for key,label in [('w_pad','Horizontal padding (inches)'),('h_pad','Vertical padding (inches)')]:self.number(f,s,key,label,0,2,3)
            for key,label in [('wspace','Horizontal subplot spacing (fraction)'),('hspace','Vertical subplot spacing (fraction)'),('left','Left margin (fraction)'),('right','Right margin (fraction)'),('bottom','Bottom margin (fraction)'),('top','Top margin (fraction)')]:self.number(f,s,key,label,0,.45,3)
            self.entry(f,s,'figure_color','Figure background color (blank = white)')
            self.entry(f,s,'axes_color','Axes background color (blank = original)')
            f=self.page('Fonts / export')
            self.entry(f,s,'font_family','Font family (blank = Matplotlib default)')
            for key,label in [('figure_title_size','Figure title'),('title_size','Panel titles'),('label_size','Axis labels'),('tick_size','Tick labels / exponent'),('legend_size','Legend text / title'),('colorbar_label_size','Colorbar labels'),('colorbar_tick_size','Colorbar ticks')]:self.number(f,s,key,label+' (pt)',4,72,1)
            self.number(f,s,'dpi','Export DPI (PNG / rasterized artists)',50,1200,0)
            self.check(f,s,'transparent','Transparent exported background')
            self.check(f,s,'crop','Tight crop on export (changes output dimensions)')
            for i,ax in enumerate(plot.data_axes):
                cfg=plot_axis_defaults() | s['axes'].get(i,{})
                s['axes'][i]=cfg
                f=self.page(f'Panel {i+1}')
                f.addRow(QLabel('Original panel: '+plot.original_titles[i]))
                for key,label,default in [('title','Panel title',ax.get_title()),('xlabel','X-axis label',ax.get_xlabel()),('ylabel','Y-axis label',ax.get_ylabel())]:self.override(f,cfg,key,label,default)
                for d in ('x','y'):
                    self.choice(f,cfg,d+'scale',d.upper()+' scale',['Auto','Linear','Log','Symlog'])
                    limits=getattr(ax,'get_'+d+'lim')()
                    self.entry(f,cfg,d+'min',d.upper()+' minimum',f'{limits[0]:.8g}')
                    self.entry(f,cfg,d+'max',d.upper()+' maximum',f'{limits[1]:.8g}')
                for key,label in [('title_size','Title'),('xlabel_size','X label'),('ylabel_size','Y label'),('xtick_size','X ticks'),('ytick_size','Y ticks'),('legend_size','Legend')]:self.number(f,cfg,key,label+' font (pt; 0 = figure default)',0,72,1)
                self.number(f,cfg,'xrotation','X tick rotation (degrees)',-180,180,1)
                self.number(f,cfg,'yrotation','Y tick rotation (degrees)',-180,180,1)
                self.choice(f,cfg,'grid','Grid',['Auto','On','Off'])
                self.choice(f,cfg,'legend','Legend visibility',['Auto','Show','Hide'])
                self.choice(f,cfg,'legend_loc','Legend position',['Auto','upper right','upper left','lower left','lower right','center left','center right','lower center','upper center','center'])
                self.override(f,cfg,'legend_title','Legend title',ax.get_legend().get_title().get_text() if ax.get_legend() else '')
                self.number(f,cfg,'legend_columns','Legend columns',1,8,0)
                self.check(f,cfg,'legend_frame','Legend frame')
                self.number(f,cfg,'legend_alpha','Legend background opacity',0,1,2)
                self.number(f,cfg,'linewidth','Line width (0 = original)',0,10,2)
                self.number(f,cfg,'markersize','Marker size (0 = original)',0,30,2)
                self.number(f,cfg,'alpha','Artist opacity (−1 = original)',-1,1,2)
                _, labels=ax.get_legend_handles_labels()
                for label in dict.fromkeys(labels):
                    row=cfg['series'].setdefault(label,dict(label=None,color='',visible=True))
                    f.addRow(QLabel('Series: '+label))
                    self.override(f,row,'label','Legend label',label)
                    self.entry(f,row,'color','Series color (e.g. #1f77b4)')
                    self.check(f,row,'visible','Include this entry in legend')
            for i,cb in enumerate(plot.colorbars()):
                cfg=s['colorbars'].setdefault(i,dict(label=None,cmap='',vmin='',vmax=''))
                f=self.page(f'Colorbar {i+1}')
                self.override(f,cfg,'label','Colorbar label',cb.ax.get_ylabel() or cb.ax.get_xlabel())
                from matplotlib.colors import ListedColormap
                binary=isinstance(cb.mappable.cmap,ListedColormap) and cb.mappable.cmap.N==2
                if binary:f.addRow(QLabel('Binary diagnostic map: false/true color mapping is retained.'))
                else:
                    self.choice(f,cfg,'cmap','Color map',['','viridis','plasma','inferno','magma','cividis','turbo','gray','coolwarm','RdBu_r','viridis_r'])
                    lo,hi=cb.mappable.get_clim()
                    self.entry(f,cfg,'vmin','Color minimum',f'{lo:.8g}')
                    self.entry(f,cfg,'vmax','Color maximum',f'{hi:.8g}')
            buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel|QDialogButtonBox.StandardButton.RestoreDefaults)
            buttons.accepted.connect(self.confirm);buttons.rejected.connect(self.reject)
            buttons.button(QDialogButtonBox.StandardButton.RestoreDefaults).clicked.connect(self.reset_all)
            layout.addWidget(buttons)

        def page(self,title):
            scroll=QScrollArea();scroll.setWidgetResizable(True);w=QWidget();f=QFormLayout(w)
            f.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
            scroll.setWidget(w);self.tabs.addTab(scroll,title);return f
        def entry(self,f,cfg,key,label,placeholder=''):
            w=QLineEdit(str(cfg.get(key,'')));w.setPlaceholderText(placeholder);f.addRow(label,w)
            self.readers.append(lambda c=cfg,k=key,w=w:c.__setitem__(k,w.text().strip()))
        def override(self,f,cfg,key,label,default):
            w=QWidget();row=QHBoxLayout(w);row.setContentsMargins(0,0,0,0)
            check=QCheckBox('Override');check.setChecked(cfg.get(key) is not None)
            text=QLineEdit(default if cfg.get(key) is None else cfg[key]);text.setEnabled(check.isChecked())
            check.toggled.connect(text.setEnabled);row.addWidget(check);row.addWidget(text,1);f.addRow(label,w)
            self.readers.append(lambda c=cfg,k=key,w=text,ch=check:c.__setitem__(k,w.text() if ch.isChecked() else None))
        def number(self,f,cfg,key,label,lo,hi,decimals):
            w=QDoubleSpinBox() if decimals else QSpinBox()
            if decimals:w.setDecimals(decimals);w.setSingleStep(.1 if decimals<3 else .01)
            w.setRange(lo,hi);w.setValue(cfg[key] if decimals else int(cfg[key]));f.addRow(label,w)
            self.readers.append(lambda c=cfg,k=key,w=w:c.__setitem__(k,w.value()))
            return w
        def check(self,f,cfg,key,label):
            w=QCheckBox(label);w.setChecked(cfg[key]);f.addRow(w)
            self.readers.append(lambda c=cfg,k=key,w=w:c.__setitem__(k,w.isChecked()))
            return w
        def choice(self,f,cfg,key,label,options):
            w=QComboBox();w.addItems(options);w.setCurrentText(cfg.get(key,options[0]));f.addRow(label,w)
            self.readers.append(lambda c=cfg,k=key,w=w:c.__setitem__(k,w.currentText()))
        def reset_all(self):
            if QMessageBox.question(self,'Restore defaults','Reset all plot settings for this tab?')==QMessageBox.StandardButton.Yes:
                self.settings=plot_defaults();self.accept()
        def confirm(self):
            from matplotlib.colors import is_color_like
            for read in self.readers:read()
            s=self.settings
            try:
                if s['left']+s['right']>=.85 or s['top']+s['bottom']>=.85:raise ValueError('Margins leave too little space for the plots.')
                if s['order']:
                    order=[int(v.strip()) for v in s['order'].split(',')]
                    if sorted(order)!=list(range(1,len(self.plot.data_axes)+1)):raise ValueError('Panel order must contain each current panel number once.')
                if s['fixed_canvas'] and s['width']*s['height']*self.plot.fig.dpi**2>40_000_000:
                    raise ValueError('On-screen figure exceeds 40 million device pixels. Reduce width or height, or use fit-to-window.')
                for col in (s['figure_color'],s['axes_color'],*(item['color'] for a in s['axes'].values() for item in a['series'].values())):
                    if col and not is_color_like(col):raise ValueError(f'Invalid Matplotlib color: {col}')
                for i,cfg in s['axes'].items():
                    if i>=len(self.plot.data_axes):continue
                    for d in ('x','y'):
                        lo,hi=cfg[d+'min'],cfg[d+'max']
                        vals=[float(v) for v in (lo,hi) if v!='']
                        if not np.isfinite(vals).all() or (len(vals)==2 and vals[0]>=vals[1]):raise ValueError(f'Panel {i+1}: invalid {d}-axis limits.')
                        actual=self.plot.data_axes[i].get_xscale() if d=='x' else self.plot.data_axes[i].get_yscale()
                        if (cfg[d+'scale']=='Log' or cfg[d+'scale']=='Auto' and actual=='log') and any(v<=0 for v in vals):raise ValueError(f'Panel {i+1}: log limits must be positive.')
                for i,cfg in s['colorbars'].items():
                    vals=[float(cfg[k]) for k in ('vmin','vmax') if cfg.get(k,'')!='']
                    if not np.isfinite(vals).all() or (len(vals)==2 and vals[0]>=vals[1]):raise ValueError(f'Colorbar {i+1}: invalid color limits.')
            except (ValueError,IndexError) as exc:QMessageBox.warning(self,'Invalid plot settings',str(exc));return
            self.accept()

    class Plot(QWidget):
        def __init__(self):
            super().__init__();layout=QVBoxLayout(self)
            self.settings=plot_defaults();self.data_axes=[];self.original_titles=[];self.redraw=None
            self.fig=Figure(figsize=(10,7),layout='constrained');self.canvas=FigureCanvasQTAgg(self.fig)
            self.toolbar=SafeNavigationToolbar(self.canvas,self)
            toolbar_row=QHBoxLayout();layout.addLayout(toolbar_row);toolbar_row.addWidget(self.toolbar,1)
            self.size_label=QLabel('Fit to window');toolbar_row.addWidget(self.size_label)
            self.settings_button=QPushButton('Plot settings…');self.settings_button.setEnabled(False);self.settings_button.clicked.connect(self.edit_settings);toolbar_row.addWidget(self.settings_button)
            self.scroll=QScrollArea();self.scroll.setWidgetResizable(True);self.scroll.setAlignment(Qt.AlignmentFlag.AlignCenter);self.scroll.setWidget(self.canvas);layout.addWidget(self.scroll,1)
        def axes(self,nrows=2,ncols=2):
            self.data_axes=list(plot_subplot_axes(self.fig,self.settings,nrows,ncols));return self.data_axes
        def colorbars(self):
            return [a._colorbar for a in self.fig.axes if getattr(a,'_colorbar',None) is not None]
        def size_canvas(self):
            s=self.settings
            if s['fixed_canvas']:
                # Qt widget sizes are logical pixels; figure.dpi includes device scaling.
                dpi=self.fig.dpi/(self.canvas.device_pixel_ratio or 1)
                w,h=round(s['width']*dpi),round(s['height']*dpi)
                self.scroll.setWidgetResizable(False)
                self.canvas.setSizePolicy(QSizePolicy.Policy.Fixed,QSizePolicy.Policy.Fixed)
                self.canvas.setFixedSize(w,h)
                self.canvas.resize(w,h)
                self.size_label.setText(f"{s['width']:g} × {s['height']:g} in | fixed")
            else:
                self.canvas.setMinimumSize(0,0);self.canvas.setMaximumSize(16777215,16777215)
                self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding,QSizePolicy.Policy.Expanding)
                self.scroll.setWidgetResizable(True)
                self.size_label.setText('Fit to window')
            self.canvas.updateGeometry()
            self.scroll.updateGeometry()
        def done(self):
            self.original_titles=[ax.get_title() for ax in self.data_axes]
            notices=plot_apply_style(self.fig,self.data_axes,self.settings)
            self.size_canvas();self.toolbar.update();self.settings_button.setEnabled(bool(self.data_axes));self.canvas.draw_idle()
            if notices:self.window().statusBar().showMessage('; '.join(notices))
        def edit_settings(self):
            if not self.data_axes or self.redraw is None:return
            dialog=PlotSettingsDialog(self)
            if dialog.exec()!=QDialog.DialogCode.Accepted:return
            old=self.settings
            self.settings=dialog.settings
            presentation_only={'width','height','fixed_canvas','dpi','transparent','crop'}
            if all(old.get(k)==self.settings.get(k) for k in set(old)|set(self.settings) if k not in presentation_only):
                self.size_canvas();self.canvas.draw_idle()
            else:
                self.redraw()
        def save_dialog(self,*_):
            if not self.data_axes:return
            p,_=QFileDialog.getSaveFileName(self,'Save plot','calibration_plot.png','PNG (*.png);;PDF (*.pdf);;SVG (*.svg)')
            if not p:return
            try:
                self.save(p);self.window().statusBar().showMessage(f'Saved {p}')
            except Exception as exc:QMessageBox.critical(self,'Save failed',str(exc))
        def save(self,path):
            s=self.settings;old=self.fig.get_size_inches().copy()
            # Export safety is independent of on-screen figure sizing.
            if s['width']*s['height']*s['dpi']**2>40_000_000:
                raise ValueError('Export exceeds 40 million pixels. Reduce width, height or export DPI.')
            try:
                self.fig.set_size_inches(s['width'],s['height'],forward=False)
                self.fig.savefig(path,dpi=s['dpi'],transparent=s['transparent'],bbox_inches='tight' if s['crop'] else None)
            finally:
                self.fig.set_size_inches(old,forward=False);self.canvas.draw_idle()

    class Window(QMainWindow):
        def __init__(self):
            super().__init__();self.setWindowTitle('Timepix3 Calibration Matrix Analyzer');self.resize(1350,900)
            self.coeff=None;self.meta=None;self.values=None;self.flags=None;self.report=None
            root=QWidget();self.setCentralWidget(root); layout=QVBoxLayout(root)
            top=QHBoxLayout();layout.addLayout(top)
            self.load_button=QPushButton('Open calibration XML');self.load_button.clicked.connect(self.open_file);top.addWidget(self.load_button)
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
            for name,w in [('Nominal threshold (keV)',self.threshold),('Reference (keV)',self.reference),('Probe ToT',self.tot),('Scope',self.scope),('Pixel axis',self.indexing),('Bins',self.bins)]:
                group=QVBoxLayout();group.addWidget(QLabel(name));group.addWidget(w);controls.addLayout(group)
            controls.addWidget(self.robust)
            self.refresh_button=QPushButton('Refresh / recompute');self.refresh_button.clicked.connect(self.refresh);controls.addWidget(self.refresh_button)
            layout.addWidget(QLabel('Probe ToT is hypothetical, not acquisition data. Change settings and click Refresh. Map orientation follows preprocessor.'))
            self.tabs=QTabWidget();layout.addWidget(self.tabs,1)
            summary_tab=QWidget();summary_layout=QVBoxLayout(summary_tab)
            self.summary=QPlainTextEdit();self.summary.setReadOnly(True);self.summary.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont));self.summary.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
            summary_style=QPushButton('Summary font…');summary_style.clicked.connect(self.summary_font);summary_layout.addWidget(summary_style,alignment=Qt.AlignmentFlag.AlignRight);summary_layout.addWidget(self.summary,1);self.tabs.addTab(summary_tab,'Summary / diagnostics')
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
            densitytab=QWidget();dl=QVBoxLayout(densitytab)
            dr=QHBoxLayout();dl.addLayout(dr)
            self.density_mode=QComboBox();self.density_mode.addItems(['Forward: energy → ToT','Inverse: ToT → energy'])
            self.density_scope=QComboBox();self.density_scope.addItems(['Both chips combined','Chip 0','Chip 1','Side-by-side chips'])
            self.density_linear=QComboBox();self.density_linear.addItems(['All calibrations','Exclude c = 0','Only c = 0'])
            self.density_color=QComboBox();self.density_color.addItems(['Linear color scale','Logarithmic color scale'])
            self.density_units=QComboBox();self.density_units.addItems(['Pixel counts','Percent of selected pixels'])
            for w in (self.density_mode,self.density_scope,self.density_linear,self.density_color,self.density_units):dr.addWidget(w)
            dr2=QHBoxLayout();dl.addLayout(dr2)
            self.density_axes=[self.double(v,-10000 if i in (0,3) else .001 if i in (2,5) else 0,10000,3) for i,v in enumerate((5,60,.25,0,85,.5))]
            self.density_labels=[]
            for w in self.density_axes:
                group=QVBoxLayout();label=QLabel();self.density_labels.append(label);group.addWidget(label);group.addWidget(w);dr2.addLayout(group)
            dr3=QHBoxLayout();dl.addLayout(dr3)
            self.density_nonnegative=QCheckBox('Exclude negative ToT');self.density_nonnegative.setChecked(True);dr3.addWidget(self.density_nonnegative)
            self.density_markers=QCheckBox('Threshold / reference');self.density_markers.setChecked(True);dr3.addWidget(self.density_markers)
            self.density_overlays={}
            for key in ('mean','median','68%','95%','99%'):
                w=QCheckBox(key.capitalize());self.density_overlays[key]=w;dr3.addWidget(w)
            dr3.addStretch();self.density_button=QPushButton('Compute density');self.density_button.clicked.connect(self.refresh_density);dr3.addWidget(self.density_button)
            self.density_note=QLabel('Counts physical pixels, not photon hits. Change controls and click Compute density. Percentages use selected pixel count, including excluded responses.');self.density_note.setWordWrap(True);dl.addWidget(self.density_note)
            self.density_audit=QLabel();self.density_audit.setWordWrap(True);dl.addWidget(self.density_audit)
            self.density_plot=Plot();dl.addWidget(self.density_plot,1);self.tabs.addTab(densitytab,'Calibration curve density')
            outtab=QWidget();ol=QVBoxLayout(outtab)
            or1=QHBoxLayout();ol.addLayout(or1)
            self.out_method=QComboBox();self.out_method.addItems(['Relative gain limits','Robust MAD z-score','Full curve RMS','Any of the three']);self.out_method.setCurrentIndex(3)
            self.out_ref=self.double(26.5,.001,1000,3);self.out_low=self.double(80,.01,99.99,2);self.out_high=self.double(120,100.01,10000,2)
            self.out_z=self.double(3.5,.01,1000,2);self.out_rms=self.double(3,.001,10000,3)
            for name,w in [('Criterion',self.out_method),('Reference (keV)',self.out_ref),('Low gain (%)',self.out_low),('High gain (%)',self.out_high),('MAD |z| limit',self.out_z),('RMS limit (counts)',self.out_rms)]:
                g=QVBoxLayout();g.addWidget(QLabel(name));g.addWidget(w);or1.addLayout(g)
            or2=QHBoxLayout();ol.addLayout(or2)
            self.out_grid=[self.double(v,.001 if i in (2,4,5) else 0,10000,3) for i,v in enumerate((5,30,.25,0,85,.5))]
            # ToT minimum may be zero; density shows nonnegative predictions.
            for name,w in zip(('Energy min (keV)','Energy max (keV)','Energy step (keV)','ToT min','ToT max','ToT bin width'),self.out_grid):
                g=QVBoxLayout();g.addWidget(QLabel(name));g.addWidget(w);or2.addLayout(g)
            self.out_button=QPushButton('Analyze outliers');self.out_button.clicked.connect(self.start_outliers);or2.addWidget(self.out_button)
            self.out_note=QLabel('Both chips analyzed against their own medians. Criteria are adjustable diagnostics, not manufacturer limits. Click Analyze outliers.');self.out_note.setWordWrap(True);ol.addWidget(self.out_note)
            self.out_summary=QLabel();self.out_summary.setWordWrap(True);self.out_summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse);ol.addWidget(self.out_summary)
            self.out_tabs=QTabWidget();ol.addWidget(self.out_tabs,1)
            self.out_overview=Plot();self.out_maps=Plot();self.out_density=Plot()
            for p,title in [(self.out_overview,'Outlier map / distributions'),(self.out_maps,'Sensitivity maps')]:
                self.out_tabs.addTab(p,title);p.redraw=self.draw_outlier_current
            densitypage=QWidget();densitylayout=QVBoxLayout(densitypage);densityrow=QHBoxLayout();densitylayout.addLayout(densityrow)
            self.out_density_scale=QComboBox();self.out_density_scale.addItems(['Logarithmic color scale','Linear color scale'])
            self.out_density_units=QComboBox();self.out_density_units.addItems(['Percent of group pixels','Pixel counts'])
            densityrow.addWidget(self.out_density_scale);densityrow.addWidget(self.out_density_units);densityrow.addStretch()
            self.out_density_audit=QLabel();self.out_density_audit.setWordWrap(True);densitylayout.addWidget(self.out_density_audit)
            densitylayout.addWidget(self.out_density,1);self.out_tabs.addTab(densitypage,'Typical vs flagged density');self.out_density.redraw=self.draw_outlier_current
            self.out_density_scale.currentIndexChanged.connect(self.draw_outlier_current);self.out_density_units.currentIndexChanged.connect(self.draw_outlier_current)
            tablepage=QWidget();tl=QVBoxLayout(tablepage);tr=QHBoxLayout();tl.addLayout(tr)
            for text,fn in [('Inspect selected pixel',self.inspect_outlier),('Export flagged CSV',self.export_outlier_csv),('Export flagged JSON',self.export_outlier_json)]:
                b=QPushButton(text);b.clicked.connect(fn);tr.addWidget(b)
            tr.addStretch();self.out_table=QTableView();self.out_table.setSortingEnabled(True);self.out_table.setSelectionBehavior(QTableView.SelectionBehavior.SelectRows);self.out_table.setSelectionMode(QTableView.SelectionMode.SingleSelection);self.out_table.doubleClicked.connect(self.inspect_outlier);tl.addWidget(self.out_table,1);self.out_tabs.addTab(tablepage,'Ranked pixel table')
            portpage=QWidget();pl=QVBoxLayout(portpage);pr=QHBoxLayout();pl.addLayout(pr)
            self.port_load=QPushButton('Load IFM port ROIs JSON…');self.port_load.clicked.connect(self.open_port_rois);pr.addWidget(self.port_load)
            self.port_clear=QPushButton('Clear ROIs');self.port_clear.clicked.connect(self.clear_port_rois);pr.addWidget(self.port_clear)
            self.port_state=QComboBox();self.port_state.addItems(['Object out','Object in']);pr.addWidget(self.port_state);pr.addStretch()
            self.port_note=QLabel('Load an ROI JSON, then Analyze outliers.');self.port_note.setWordWrap(True);pl.addWidget(self.port_note)
            self.port_summary=QPlainTextEdit();self.port_summary.setReadOnly(True);self.port_summary.setMaximumHeight(190);self.port_summary.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont));pl.addWidget(self.port_summary)
            self.port_plot=Plot();self.port_plot.redraw=self.draw_outlier_current;pl.addWidget(self.port_plot,1);self.out_tabs.addTab(portpage,'IFM port overlap')
            self.port_meta=None;self.port_members=None
            self.port_state.currentIndexChanged.connect(self.refresh_port_view)
            self.out_tabs.currentChanged.connect(self.draw_outlier_current)
            self.out_result=None;self.out_worker=None;self.out_pending=None;self.out_panels=None;self.out_proxy=None;self.out_columns=None;self.out_settings=None
            self.tabs.addTab(outtab,'Calibration outliers')
            self.guide=QTextBrowser();self.guide.setHtml(USER_GUIDE_HTML);self.tabs.addTab(self.guide,'Help / User Guide')
            self.last_density_render=None
            for p in (self.index_plot,self.dist_plot,self.map_plot,self.response_plot,self.flag_plot,self.pixel_plot):p.redraw=self.draw_current
            self.density_plot.redraw=self.redraw_density_style
            self.density_cache_key=None
            self.density_numeric_key=None;self.density_numeric_panels=None
            self.density_worker=None;self.density_pending=None;self.close_after_density=False
            self.density_mode.currentIndexChanged.connect(self.set_density_mode);self.set_density_mode(0)
            self.tabs.currentChanged.connect(self.draw_current)
            self.flag_select.currentIndexChanged.connect(lambda _:self.draw_current())
            for w in (self.pixel,self.emax,self.inverse_max):w.valueChanged.connect(lambda _:self.draw_current())
            self.statusBar().showMessage('Open a calibration XML to begin.')
            if initial_xml:self.load(initial_xml)

        def port_key(self):
            return ('out','in')[self.port_state.currentIndex()]

        def open_port_rois(self):
            p,_=QFileDialog.getOpenFileName(self,'Load IFM port ROI definitions','','JSON (*.json)')
            if not p:return
            try:
                meta=load_port_rois(p);members=port_membership(meta)
            except Exception as exc:QMessageBox.warning(self,'ROI loading failed',str(exc));return
            self.port_meta,self.port_members=meta,members
            self.rebuild_outlier_table();self.refresh_port_view()

        def clear_port_rois(self):
            self.port_meta=None;self.port_members=None
            self.rebuild_outlier_table();self.refresh_port_view()

        def rebuild_outlier_table(self):
            if self.out_result is None:return
            self.out_columns=outlier_columns(self.coeff,self.out_result)
            if self.port_members is not None:
                self.out_columns.update(port_out=self.port_members['out'],port_in=self.port_members['in'])
            old=self.out_proxy
            self.out_proxy=QSortFilterProxyModel(self.out_table);self.out_model=OutlierTable(self.out_columns,self.out_result['ids'],self.out_proxy);self.out_proxy.setSourceModel(self.out_model);self.out_proxy.setSortRole(Qt.ItemDataRole.UserRole);self.out_table.setModel(self.out_proxy);self.out_table.sortByColumn(list(self.out_columns).index('severity'),Qt.SortOrder.DescendingOrder)
            if old is not None:old.deleteLater()

        def refresh_port_view(self,*_):
            self.port_summary.clear()
            if self.port_meta is None:
                self.port_note.setText('Load an IFM ROI JSON to compare port locations with flagged pixels.')
            else:
                self.port_note.setText(f'{self.port_meta["path"]} | '+('Shared in/out ROIs' if self.port_meta['shared'] else 'Separate in/out ROIs')+' | Upper bounds excluded. Red = flagged; blue outline = port. Counts are physical pixels, not hits.')
                if self.out_result is None:
                    self.port_summary.setPlainText('ROI file loaded. Click Analyze outliers to compute overlap.')
                else:
                    r=port_overlap_report(self.port_meta,self.port_members,self.out_result)['states'][self.port_key()]
                    lines=[f'{"Port":<6} {"Chip":<7} {"Pixels":>7} {"Flagged":>8} {"Percent":>9}   Detector coordinates of flagged pixels']
                    for q in r['ports']:
                        pct='—' if q['percent'] is None else f'{q["percent"]:.2f}%'
                        coords=', '.join(f'({v["detector_x"]},{v["detector_y"]})' for v in q['flagged_pixels']) or '—'
                        lines.append(f'{q["port"]:<6} {",".join(map(str,q["chips"])) or "—":<7} {q["pixel_count"]:>7} {q["flagged_count"]:>8} {pct:>9}   {coords}')
                    lines.append(f'Total unique pixels in selected ROI set: {r["flagged_count"]:,} flagged / {r["pixel_count"]:,} pixels.')
                    self.port_summary.setPlainText('\n'.join(lines))
            if self.port_meta is None or self.out_result is None:
                self.port_plot.fig.clear();self.port_plot.data_axes=[];self.port_plot.settings_button.setEnabled(False);self.port_plot.canvas.draw_idle()
            self.draw_outlier_current()

        def start_outliers(self):
            if self.coeff is None or self.out_worker is not None or self.density_worker is not None:return
            s=dict(method=('relative','mad','rms','any')[self.out_method.currentIndex()],reference_keV=self.out_ref.value(),low_fraction=self.out_low.value()/100,high_fraction=self.out_high.value()/100,mad_limit=self.out_z.value(),rms_limit_counts=self.out_rms.value(),grid=tuple(w.value() for w in self.out_grid),nominal_threshold_keV=self.settings[0])
            try:density_grid(*s['grid'])
            except Exception as exc:QMessageBox.warning(self,'Outlier settings',str(exc));return
            self.out_pending=s;self.out_worker=OutlierWorker(self.coeff,s,self);self.out_worker.finished.connect(self.outlier_finished)
            for w in (self.load_button,self.refresh_button,self.density_button,self.out_button):w.setEnabled(False)
            self.out_note.setText('Computing outliers and density maps in the background. Previous results remain visible until completion.')
            self.out_worker.start()

        def outlier_finished(self):
            worker=self.out_worker;self.out_worker=None
            for w in (self.load_button,self.refresh_button,self.density_button,self.out_button):w.setEnabled(True)
            try:
                if self.close_after_density:self.close();return
                if worker.error:raise RuntimeError(worker.error)
                self.out_result=worker.result;self.out_panels=worker.panels;self.out_density_grid=worker.grid;self.out_settings=self.out_pending
                self.rebuild_outlier_table()
                report=outlier_report(self.out_result,self.out_settings,self.meta)
                lines=[]
                for name,g in report['groups'].items():
                    f=g['flags'];lines.append(f'{name}: {g["selected_outliers"]:,}/{g["pixel_count"]:,} ({g["percent"]:.4f}%) flagged | low {f["low_gain"]:,}, high {f["high_gain"]:,}, MAD {f["mad_outlier"]:,}, RMS {f["curve_outlier"]:,}, invalid slope {f["invalid_slope"]:,}, incomplete curve {f["incomplete_curve"]:,}')
                lines.extend(f'Chip {b["chip"]}: median slope {b["median_slope"]:.5g} counts/keV; MAD {b["mad_slope"]:.5g}' for b in report['baselines'])
                self.out_summary.setText('\n'.join(lines))
                self.out_note.setText(f'Computed: {self.out_settings["method"]} | reference {self.out_settings["reference_keV"]:g} keV | RMS energy {self.out_density_grid[0][0]:g}–{self.out_density_grid[0][-1]:g} keV. Flags overlap; invalid slope always flagged, incomplete curves flagged when RMS active. Click Analyze to apply changed controls.')
                self.refresh_port_view()
            except Exception as exc:
                self.out_note.setText('Outlier analysis failed: '+str(exc));QMessageBox.warning(self,'Outlier error',str(exc))
            finally:worker.deleteLater();self.out_pending=None

        def draw_outlier_current(self,*_):
            if self.out_result is None:return
            r=self.out_result;s=self.out_settings;idx=self.out_tabs.currentIndex()
            try:
                if idx==0:
                    p=self.out_overview;draw_outlier_overview(p.fig,r,s['reference_keV'],p.axes,rois=None if self.port_meta is None else self.port_meta['rois'][self.port_key()]);p.done()
                elif idx==1:
                    p=self.out_maps;axes=p.axes()
                    for ax,key,label,unit in zip(axes,('slope','energy_per_count','relative_gain','curve_rms'),('Calibration slope','Local inverse sensitivity','Relative to chip median','Full curve RMS'),('ToT counts/keV','keV/count','Ratio','ToT counts')):
                        m=detector_map(r[key]);im=ax.imshow(np.ma.masked_invalid(m),origin='lower',aspect='equal',interpolation='nearest',cmap='viridis');ax.axvline(255.5,color='white',ls='--',lw=.7);ax.set(title=label,xlabel='Detector x',ylabel='Detector y');p.fig.colorbar(im,ax=ax,shrink=.75,label=unit)
                    p.done()
                elif idx==2:
                    p=self.out_density;x,xe,ye=self.out_density_grid;draw_density_figure(p.fig,self.out_panels,x,xe,ye,'forward',self.out_density_scale.currentIndex()==0,self.out_density_units.currentIndex()==0,(),s['nominal_threshold_keV'],s['reference_keV'],axes_factory=p.axes);p.done()
                    self.out_density_audit.setText('Pixel-samples (not unique pixels): '+ '; '.join(f'{name}: {int(q["counts"].sum()):,} shown, {int(q["excluded"].sum()):,} excluded' for name,q in self.out_panels)+'. Percentages use each group size; both panels share one scale.')
                elif idx==4 and self.port_meta is not None:
                    p=self.port_plot;draw_port_overlap(p.fig,self.port_meta,self.port_members,r,self.port_key(),p.axes);p.done()
            except Exception as exc:QMessageBox.warning(self,'Outlier plot error',str(exc))

        def inspect_outlier(self,*_):
            index=self.out_table.currentIndex()
            if self.out_proxy is None or not index.isValid():return
            row=self.out_proxy.mapToSource(index).row();pixel=int(self.out_model.ids[row]);self.pixel.setValue(pixel);self.tabs.setCurrentIndex(6)

        def export_outlier_csv(self):
            if self.out_result is None:return
            p,_=QFileDialog.getSaveFileName(self,'Export flagged physical pixels','calibration_outliers.csv','CSV (*.csv)')
            if not p:return
            try:
                ids=self.out_result['ids'];cols=self.out_columns
                with open(p,'w',newline='',encoding='utf-8') as f:
                    wr=csv.writer(f);wr.writerow(cols);wr.writerows(zip(*(v[ids] for v in cols.values())))
                self.statusBar().showMessage(f'Exported {len(ids):,} flagged pixels to {p}')
            except Exception as exc:QMessageBox.warning(self,'Outlier export error',str(exc))

        def export_outlier_json(self):
            if self.out_result is None:return
            p,_=QFileDialog.getSaveFileName(self,'Export flagged pixel report','calibration_outliers.json','JSON (*.json)')
            if not p:return
            try:
                def clean(v):
                    if isinstance(v,np.generic):v=v.item()
                    if isinstance(v,float) and not np.isfinite(v):return None
                    if isinstance(v,dict):return {k:clean(x) for k,x in v.items()}
                    if isinstance(v,(tuple,list)):return [clean(x) for x in v]
                    return v
                report=outlier_report(self.out_result,self.out_settings,self.meta)
                if self.port_meta is not None:report['port_overlap']=port_overlap_report(self.port_meta,self.port_members,self.out_result)
                cols=self.out_columns;report['flagged_pixels']=[{k:clean(v[i]) for k,v in cols.items()} for i in self.out_result['ids']]
                Path(p).write_text(json.dumps(clean(report),indent=2,allow_nan=False),encoding='utf-8');self.statusBar().showMessage(f'Saved {p}')
            except Exception as exc:QMessageBox.warning(self,'Outlier export error',str(exc))

        def summary_font(self):
            font,ok=QFontDialog.getFont(self.summary.font(),self,'Summary font')
            if ok:self.summary.setFont(font)

        def redraw_density_style(self):
            if self.last_density_render is None:return
            try:self.render_density(*self.last_density_render)
            except Exception as exc:QMessageBox.warning(self,'Density plot error',str(exc))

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
            self.coeff,self.meta=coeff,meta;self.density_cache_key=None;self.last_density_render=None
            self.density_plot.settings_button.setEnabled(False)
            self.density_numeric_key=None;self.density_numeric_panels=None
            self.out_result=None;self.out_panels=None;self.out_columns=None;self.out_settings=None
            self.out_table.setModel(None)
            if self.out_proxy is not None:self.out_proxy.deleteLater();self.out_proxy=None
            self.out_summary.clear();self.out_density_audit.clear();self.out_note.setText('New XML loaded. Click Analyze outliers.')
            for p in (self.out_overview,self.out_maps,self.out_density):
                p.fig.clear();p.data_axes=[];p.settings_button.setEnabled(False);p.canvas.draw_idle()
            self.refresh_port_view()
            self.path.setText(str(path));self.refresh()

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
            audit=self.meta.get('coefficient_audit',{})
            if audit:
                details=['XML source sections: '+str(self.meta['coefficient_sources']),
                         'Mapping: caliba -> a, calibb -> b, calibc -> c, calibt -> t.',
                         't is the model pole (c != 0), not the hardware threshold.',
                         'Raw XML layout: '+str(self.meta['xml_layout']),
                         'Raw XML chip settings: '+str(self.meta['xml_chip_settings']),
                         f'Candidate T({audit["anchor_keV"]:g} keV)=0 anchor; tolerance {audit["tolerance_counts"]:g} counts:']
                for group,counts in audit['groups'].items():
                    details.append(f'{group}: c=5 {counts["c_equal_5"]:,}; c=0 {counts["c_equal_0"]:,}; t=0 {counts["t_equal_0"]:,}; anchor matches {counts["anchor_matches"]:,}/{counts["anchor_evaluated"]:,}; mismatches {counts["anchor_mismatches"]:,}; not evaluated {counts["anchor_not_evaluated"]:,}')
                lines[4:4]=details+['']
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
                elif tab==7:self.draw_density()
                elif tab==8:self.draw_outlier_current()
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
                ax.grid(alpha=.2);ax.legend(fontsize=8,loc='upper right')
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
            if 0<=t<=mx:ax.axvline(t,color='gray',ls=':',label='t asymptote' if c!=0 else 't solver boundary (c=0)')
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

        def set_density_mode(self,index):
            inverse=index==1
            labels=('ToT min','ToT max','ToT step','Energy min (keV)','Energy max (keV)','Energy bin (keV)') if inverse else ('Energy min (keV)','Energy max (keV)','Energy step (keV)','ToT min','ToT max','ToT bin width')
            defaults=(1,100,1,0,85,.25) if inverse else (5,60,.25,0,85,.5)
            for label,w,name,value in zip(self.density_labels,self.density_axes,labels,defaults):label.setText(name);w.setValue(value)
            self.density_nonnegative.setEnabled(not inverse)
            self.density_audit.setText('Click Compute density to apply these settings.')

        def refresh_density(self):
            if self.coeff is None:return
            try:self.draw_density(force=True)
            except Exception as exc:QMessageBox.warning(self,'Density plot error',str(exc))

        def draw_density(self,force=False):
            # A running worker owns a snapshot of the requested settings.
            if self.density_worker is not None or self.out_worker is not None:return
            mode=('forward','inverse')[self.density_mode.currentIndex()]
            scope=self.density_scope.currentIndex();linear=('all','exclude','only')[self.density_linear.currentIndex()]
            grid=tuple(w.value() for w in self.density_axes)
            log=self.density_color.currentIndex()==1;normalized=self.density_units.currentIndex()==1
            nonnegative=self.density_nonnegative.isChecked();markers=self.density_markers.isChecked()
            overlays=tuple(k for k,w in self.density_overlays.items() if w.isChecked())
            threshold,reference,_=self.settings
            numeric_key=(id(self.coeff),mode,scope,linear,grid,nonnegative)
            key=(numeric_key,log,normalized,markers,overlays,threshold,reference)
            if not force and key==self.density_cache_key:return
            if mode=='inverse' and grid[0]<=0:raise ValueError('Inverse density requires strictly positive ToT samples.')
            if mode=='forward' and grid[0]<0:raise ValueError('Forward density requires nonnegative energy samples.')
            x,xe,ye=density_grid(*grid)
            groups=([('Both chips',slice(None))] if scope==0 else [('Chip 0',slice(0,CHIP_PIXELS))] if scope==1 else [('Chip 1',slice(CHIP_PIXELS,None))] if scope==2 else [('Chip 0',slice(0,CHIP_PIXELS)),('Chip 1',slice(CHIP_PIXELS,None))])
            pending=(key,numeric_key,x,xe,ye,mode,log,normalized,overlays,threshold,reference,markers)
            cached=self.density_numeric_panels
            if self.density_numeric_key==numeric_key and cached is not None and (not overlays or all(p['overlays'] for _,p in cached)):
                self.render_density(cached,pending);return
            self.density_pending=pending
            self.density_worker=DensityWorker(self.coeff,groups,x,ye,mode,linear,nonnegative,bool(overlays),self)
            self.density_worker.finished.connect(self.density_finished)
            for w in (self.load_button,self.refresh_button,self.density_button,self.out_button):w.setEnabled(False)
            self.density_plot.settings_button.setEnabled(False)
            self.density_audit.setText('Computing density in background. The previous plot, if present, remains visible until completion.')
            self.statusBar().showMessage('Computing calibration curve density…')
            self.density_worker.start()

        def density_finished(self):
            worker=self.density_worker;pending=self.density_pending
            self.density_worker=None;self.density_pending=None
            for w in (self.load_button,self.refresh_button,self.density_button,self.out_button):w.setEnabled(True)
            try:
                if self.close_after_density:
                    self.close();return
                if worker.error is not None:
                    raise RuntimeError(worker.error)
                self.density_numeric_key=pending[1];self.density_numeric_panels=worker.panels
                self.render_density(worker.panels,pending)
                self.statusBar().showMessage('Calibration curve density ready. Click Compute density to apply any settings changed during calculation.')
            except Exception as exc:
                self.density_audit.setText(f'Density calculation or rendering failed: {exc}')
                QMessageBox.warning(self,'Density plot error',str(exc))
            finally:
                self.density_plot.settings_button.setEnabled(self.last_density_render is not None)
                worker.deleteLater()

        def render_density(self,panels,pending):
            key,_,x,xe,ye,mode,log,normalized,overlays,threshold,reference,markers=pending
            draw_density_figure(self.density_plot.fig,panels,x,xe,ye,mode,log,normalized,overlays,threshold,reference,markers,axes_factory=self.density_plot.axes)
            audit=[]
            for name,p in panels:
                sums=p['excluded'].sum(axis=1);shown=int(p['counts'].sum())
                audit.append(f'{name}: {p["filtered_pixels"]:,} pixels removed by c filter; {shown:,} plotted pixel-samples; excluded pixel-samples: nonfinite coefficients {sums[0]:,}, invalid domain/response {sums[1]:,}, negative ToT {sums[2]:,}, outside vertical range {sums[3]:,}.')
            self.density_audit.setText(f'{len(x):,} horizontal samples ({x[0]:g}–{x[-1]:g}); {len(ye)-1:,} vertical bins. Exclusions count pixel-samples, not unique pixels. Overlays use valid responses before vertical clipping.\n'+'\n'.join(audit))
            self.density_plot.done();self.density_cache_key=key;self.last_density_render=(panels,pending)

        def closeEvent(self,event):
            # Do not destroy a live QThread (Qt can abort in that case).
            if self.density_worker is not None or self.out_worker is not None:
                self.close_after_density=True
                self.statusBar().showMessage('Closing after the current background calculation finishes…')
                event.ignore();return
            super().closeEvent(event)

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
            plots={1:self.index_plot,2:self.dist_plot,3:self.map_plot,4:self.response_plot,5:self.flag_plot,6:self.pixel_plot,7:self.density_plot};plot=plots.get(self.tabs.currentIndex())
            if self.tabs.currentIndex()==8:plot={0:self.out_overview,1:self.out_maps,2:self.out_density,4:self.port_plot}.get(self.out_tabs.currentIndex())
            if self.values is None or plot is None or not plot.data_axes:return
            if plot is self.density_plot and self.density_worker is not None:
                self.statusBar().showMessage('Save the density plot after computation finishes.');return
            p,_=QFileDialog.getSaveFileName(self,'Save plot','calibration_plot.png','PNG (*.png);;PDF (*.pdf);;SVG (*.svg)')
            if p:
                try:plot.save(p);self.statusBar().showMessage(f'Saved {p}')
                except Exception as exc:QMessageBox.critical(self,'Save failed',str(exc))

    app=QApplication.instance() or QApplication(sys.argv[:1]);window=Window()
    window.show();return app.exec()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('xml',nargs='?');args=parser.parse_args()
    return run_gui(args.xml)


if __name__=='__main__':
    sys.exit(main())
