"""Matplotlib-only spatial spectrum plot helpers."""
import numpy as np
from matplotlib import colormaps
from matplotlib.patches import Rectangle


def region_color(i):
    return colormaps['tab20']((i%20)/19)


def draw_spatial_spectra(ax, report, shown_regions, shown_sizes, total=True, log=False, normalize=False):
    edges=report['edges']; positive=False; lines=0
    for i,r in enumerate(report['results']):
        name=r['region'].name
        if name not in shown_regions: continue
        curves=[]
        if total: curves.append(('total',r['total'], '-', 1.8))
        for k in sorted(shown_sizes):
            if k in r['histograms']:
                curves.append((f'{k} hit'+('s' if k!=1 else ''),r['histograms'][k],
                               ('--',':','-.','-')[(k-1)%4],1.1))
        for label,h,ls,lw in curves:
            values=h / h.sum() if normalize and h.sum() else h
            ax.stairs(values,edges,label=f'{name} · {label} (n={int(h.sum()):,})',
                      color=region_color(i),linestyle=ls,linewidth=lw, gid=f'{name} · {label}')
            positive |= bool(np.any(h>0)); lines+=1
    ax.set(xlim=(edges[0],edges[-1]),xlabel='Reconstructed cluster energy (keV)',
           ylabel='Fraction per bin (each curve normalized)' if normalize else 'Counts per bin',
           title='Spatially selected photon energy spectra')
    if log and positive: ax.set_yscale('log',nonpositive='mask')
    if lines and lines<=18: ax.legend(fontsize=8,ncols=1 if lines<=9 else 2)
    elif lines: ax.text(.02,.98,f'{lines} curves; select fewer for legend',transform=ax.transAxes,va='top')
    else: ax.text(.5,.5,'No selected curves with matching cluster sizes',transform=ax.transAxes,ha='center')
    ax.grid(alpha=.25)


def draw_region_map(ax, hit_map, regions):
    if hit_map is not None:
        ax.imshow(np.log10(hit_map.T+1),origin='lower',extent=(-.5,511.5,-.5,255.5),
                  interpolation='nearest',cmap='viridis',aspect='equal')
    for i,r in enumerate(regions):
        for x0,x1,y0,y1 in r.bounds:
            ax.add_patch(Rectangle((x0-.5,y0-.5),x1-x0,y1-y0,fill=False,
                         edgecolor=region_color(i),linewidth=1.5))
    ax.axvline(255.5,color='gray',ls='--',lw=.7)
    ax.set(xlim=(-.5,511.5),ylim=(-.5,255.5),xlabel='Detector x (pixel)',ylabel='Detector y (pixel)',
           title='Current QC detector image (log counts); outlined spectrum regions')
