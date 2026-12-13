"""Exact constituent-hit-size statistics for the interactive spectrum.

Read-only, separate from legacy QC/export histogram calculation. A cluster size
counts constituent hit records, not necessarily distinct physical pixels.
"""
from __future__ import annotations

import numpy as np

_CHUNK = 500_000


def _size_counts(sizes):
    counts = {}
    for start in range(0, len(sizes), _CHUNK):
        values, numbers = np.unique(sizes[start:start + _CHUNK], return_counts=True)
        for size, count in zip(values, numbers):
            k = int(size)
            counts[k] = counts.get(k, 0) + int(count)
    return counts


def exact_cluster_spectra(data, qc, dataset_counts=None):
    """Use exactly the existing QC selection and edges, without reclustering.

    Dataset and time-window counts include invalid/out-of-range energies;
    selected counts and spectra include only the existing export-valid events.
    Rows include every size present in the dataset, even if no event of that
    size survives the cuts. Histogram arrays are only stored for nonempty rows.
    The caller may cache full-dataset counts until the next reconstruction.
    """
    sizes = data.cluster_size
    first, last = qc['first'], qc['last']
    edges = qc['energy_edges_keV']
    mask = qc['selection_mask']
    if dataset_counts is None:
        dataset_counts = _size_counts(sizes)
    time_counts = (dataset_counts if first == 0 and last == len(sizes)
                   else _size_counts(sizes[first:last]))
    histograms = {}
    for start in range(first, last, _CHUNK):
        stop = min(last, start + _CHUNK)
        selected = mask[start-first:stop-first]
        if not np.any(selected):
            continue
        ss = sizes[start:stop][selected]
        ee = data.energy_keV[start:stop][selected]
        for size in np.unique(ss):
            k = int(size)
            h = np.histogram(ee[ss == size], bins=edges)[0].astype(np.int64, copy=False)
            if k in histograms:
                histograms[k] += h
            else:
                histograms[k] = h
    rows = []
    total = len(sizes)
    time_total = last - first
    selected_total = int(qc['selected_photons'])
    for k in sorted(dataset_counts):
        n = dataset_counts[k]
        nt = time_counts.get(k, 0)
        ns = int(histograms[k].sum()) if k in histograms else 0
        rows.append(dict(size=k, dataset_count=n, time_count=nt, selected_count=ns,
                         dataset_fraction=n/total if total else None,
                         time_fraction=nt/time_total if time_total else None,
                         selected_fraction=ns/selected_total if selected_total else None))
    if sum(row['selected_count'] for row in rows) != selected_total:
        raise RuntimeError('Exact-size spectrum count mismatch')
    summed = np.zeros(len(edges)-1, dtype=np.int64)
    for h in histograms.values():
        summed += h
    if not np.array_equal(summed, qc['energy_counts']):
        raise RuntimeError('Exact-size spectra do not sum to the existing total spectrum')
    return dict(rows=rows, histograms=histograms, dataset_counts=dataset_counts,
                largest_dataset_size=max(dataset_counts, default=None),
                largest_time_size=max(time_counts, default=None),
                largest_selected_size=max(histograms, default=None))
