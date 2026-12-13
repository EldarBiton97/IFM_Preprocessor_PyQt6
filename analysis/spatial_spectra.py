"""Read-only energy spectra selected by reconstructed representative pixel.

Coordinates are zero-based assembled detector coordinates, with half-open ROI
bounds. No raw-hit selection, calibration, clustering, or HDF5 filtering.
"""
from __future__ import annotations
from dataclasses import dataclass
from operator import index
import numpy as np
from analysis.histograms import (SENSOR_WIDTH as WIDTH, SENSOR_HEIGHT as HEIGHT,
    selected_bounds, plot_histogram_edges, photon_energy_mask)

CHUNK = 500_000
MAX_REGIONS = 32
MAX_HISTOGRAM_CELLS = 8_000_000


@dataclass(frozen=True)
class Region:
    name: str
    bounds: tuple

    def mask(self):
        if not self.name.strip() or not self.bounds:
            raise ValueError('A region requires a name and at least one rectangle.')
        mask = np.zeros((HEIGHT, WIDTH), dtype=bool)
        for box in self.bounds:
            if len(box) != 4 or any(isinstance(v, (bool, np.bool_)) for v in box):
                raise ValueError('Expected four integer bounds x0,x1,y0,y1.')
            try:
                x0, x1, y0, y1 = map(index, box)
            except TypeError as exc:
                raise ValueError('ROI bounds must be integers.') from exc
            if not (0 <= x0 < x1 <= WIDTH and 0 <= y0 < y1 <= HEIGHT):
                raise ValueError('ROI must be nonempty and inside detector (512 × 256).')
            mask[y0:y1, x0:x1] = True
        return mask


def pixel_region(name, pixels):
    region = Region(name, tuple((x, x+1, y, y+1) for x, y in pixels))
    region.mask()
    return region


def parse_pixels(name, text):
    try:
        pixels = [tuple(map(int, part.split(','))) for part in text.split(';') if part.strip()]
        if any(len(p) != 2 for p in pixels):
            raise ValueError
    except ValueError as exc:
        raise ValueError('Enter pixels as x,y; x,y; ...') from exc
    return pixel_region(name, pixels)


def union_region(name, regions):
    return Region(name, tuple(box for r in regions for box in r.bounds))


def spatial_spectra(data, regions, start_s, end_s, energy_min_keV, energy_max_keV,
                    bin_width_keV, progress=None):
    """Calculate separate total/exact-size spectra with independent energy cuts.

    Each event belongs at most once to each region, even for overlapping boxes.
    Different comparison regions may share photons; a union is counted once.
    Time population includes all energies, including invalid calibration.
    """
    regions = tuple(regions)
    if not 1 <= len(regions) <= MAX_REGIONS:
        raise ValueError(f'Select 1–{MAX_REGIONS} regions.')
    if len({r.name for r in regions}) != len(regions):
        raise ValueError('Region names must be unique.')
    edges = plot_histogram_edges(energy_min_keV, energy_max_keV, bin_width_keV, 'Spatial spectrum')
    first, last = selected_bounds(data, start_s, end_s)
    masks = [r.mask().ravel() for r in regions]
    n_bins = len(edges)-1
    results = [dict(region=r, pixels=int(m.sum()), time_counts={}, selected_counts={},
                    invalid=0, outside_energy=0, total=np.zeros(n_bins, dtype=np.int64), histograms={})
               for r,m in zip(regions,masks)]
    allocated = len(regions)*n_bins
    if allocated > MAX_HISTOGRAM_CELLS:
        raise ValueError('Too many region histogram bins; reduce regions or increase bin width.')
    for start in range(first, last, CHUNK):
        stop = min(start+CHUNK,last)
        x, y = data.x[start:stop], data.y[start:stop]
        # Reject corrupt coordinates rather than truncating or wrapping indices.
        if (not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)) or
            np.any((x<0)|(x>=WIDTH)|(y<0)|(y>=HEIGHT)) or
            np.any(x!=np.floor(x)) or np.any(y!=np.floor(y))):
            raise ValueError('Invalid reconstructed pixel coordinates.')
        ids = y.astype(np.intp)*WIDTH+x.astype(np.intp)
        sizes = data.cluster_size[start:stop]
        energies = data.energy_keV[start:stop]
        bad = data.bad_energy_pixels[start:stop]
        good = np.isfinite(energies)&(bad==0)
        selected = photon_energy_mask(energies,bad,energy_min_keV,energy_max_keV)
        for mask,result in zip(masks,results):
            inside = mask[ids]
            if not inside.any(): continue
            ss, counts = np.unique(sizes[inside],return_counts=True)
            for k,n in zip(ss,counts):
                k=int(k); result['time_counts'][k]=result['time_counts'].get(k,0)+int(n)
            result['invalid'] += int(np.count_nonzero(inside & ~good))
            result['outside_energy'] += int(np.count_nonzero(inside & good & ~selected))
            keep = inside & selected
            if not keep.any(): continue
            e, s = energies[keep], sizes[keep]
            result['total'] += np.histogram(e,bins=edges)[0]
            for k in np.unique(s):
                k=int(k)
                if k not in result['histograms']:
                    allocated += n_bins
                    if allocated > MAX_HISTOGRAM_CELLS:
                        raise ValueError('Exact-size spectra exceed the histogram memory limit; increase bin width or select fewer regions.')
                    result['histograms'][k]=np.zeros(n_bins,dtype=np.int64)
                result['histograms'][k] += np.histogram(e[s==k],bins=edges)[0]
        if progress: progress(f'Spatial spectra: {stop-first:,}/{last-first:,} events')
    for result in results:
        result['selected_counts']={k:int(h.sum()) for k,h in result['histograms'].items()}
        n=sum(result['selected_counts'].values()); t=sum(result['time_counts'].values())
        if n!=int(result['total'].sum()) or t!=n+result['invalid']+result['outside_energy']:
            raise RuntimeError('Spatial spectrum count conservation failed.')
        result['time_total']=t; result['selected_total']=n
        result['largest_time_size']=max(result['time_counts'],default=None)
        result['largest_selected_size']=max(result['selected_counts'],default=None)
    return dict(results=results,edges=edges,start_s=start_s,end_s=end_s,
                energy_min_keV=energy_min_keV,energy_max_keV=energy_max_keV,bin_width_keV=bin_width_keV)
