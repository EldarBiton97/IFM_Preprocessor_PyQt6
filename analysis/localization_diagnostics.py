"""Phase 1: read-only localization observer of completed photon clusters.

The production representative remains the first encountered maximum-energy hit.
For diagnostics only, collapse repeated hits at a physical pixel to its largest
individual calibrated hit (not their sum). This preserves the meaning of the
production comparison while avoiding false ties at the same location.
No per-event diagnostic arrays are persisted or exported to HDF5.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import numpy as np
from numba import njit
from analysis.port_diagnostics import PortROIs, PortAccumulator, observe_ports
from analysis.port_occupancy import capture_alternatives

WIDTH, HEIGHT = 512, 256
PIXELS = WIDTH * HEIGHT
GROUPS = ('1 hit', '2 hits', '3 hits', '4 hits', '5+ hits')
POPULATIONS = ('All reconstructed clusters', 'Captured export selection')
DEFAULT_THRESHOLDS = (0., .01, .1, .25, .5, 1.)
FIELDS = ('clusters', 'fully_usable', 'competing_distinct_pixels', 'repeated_pixel_clusters',
          'extra_repeated_hits', 'exact_ties_2', 'exact_ties_3', 'exact_ties_4plus',
          'margin_overflow', 'fraction_eligible')
ALL, USABLE, COMPETING, REPEAT, EXTRA, TIE2, TIE3, TIE4, OVERFLOW, FRACTION = range(len(FIELDS))

@dataclass(frozen=True)
class LocalizationConfig:
    start_s: float = 0.
    end_s: float = 1200.
    energy_min_keV: float = 0.
    energy_max_keV: float = 60.
    thresholds_keV: tuple = DEFAULT_THRESHOLDS
    margin_bin_keV: float = .05
    margin_max_keV: float = 60.
    map_threshold_keV: float = .5
    fraction_bins: int = 100
    port_rois: PortROIs | None = None
    capture_port_occupancy: bool = False

    def validate(self):
        numbers = (self.start_s, self.end_s, self.energy_min_keV, self.energy_max_keV,
                   self.margin_bin_keV, self.margin_max_keV, self.map_threshold_keV)
        if not all(np.isfinite(numbers)) or self.end_s <= self.start_s or self.energy_max_keV <= self.energy_min_keV:
            raise ValueError('Localization: finite increasing time and energy limits required.')
        if self.margin_bin_keV <= 0 or self.margin_max_keV <= 0 or self.map_threshold_keV < 0:
            raise ValueError('Localization: positive histogram width/range and nonnegative map threshold required.')
        ratio = self.margin_max_keV / self.margin_bin_keV
        if not np.isfinite(ratio) or ratio > 10000 or ratio < 1 or abs(ratio - round(ratio)) > 1e-8:
            raise ValueError('Localization: margin range must contain an integer 1–10000 bins.')
        if len(self.thresholds_keV) > 64 or not all(np.isfinite(v) and v >= 0 for v in self.thresholds_keV):
            raise ValueError('Localization: supply at most 64 finite nonnegative thresholds.')
        if not isinstance(self.fraction_bins, int) or not 1 <= self.fraction_bins <= 1000:
            raise ValueError('Localization: fraction histogram requires 1–1000 bins.')

    @property
    def thresholds(self):
        return np.array(sorted(set((0., self.map_threshold_keV, *self.thresholds_keV))), dtype=np.float64)

    @property
    def margin_edges(self):
        return np.linspace(0., self.margin_max_keV, round(self.margin_max_keV/self.margin_bin_keV)+1)

    def parameters(self, offset):
        return np.array((self.start_s, self.end_s, self.energy_min_keV,
                         self.energy_max_keV, offset, self.map_threshold_keV), dtype=np.float64)

    def matches_selection(self, start, end, emin, emax):
        return (start, end, emin, emax) == (self.start_s, self.end_s, self.energy_min_keV, self.energy_max_keV)


def new_state(config):
    return (np.zeros((2, 5, len(FIELDS)), dtype=np.int64),
            np.zeros((2, 5, len(config.thresholds)), dtype=np.int64),
            np.zeros((2, 5, len(config.margin_edges)-1), dtype=np.int64),
            np.zeros((2, 5, config.fraction_bins), dtype=np.int64),
            np.zeros((2, HEIGHT, WIDTH), dtype=np.int64))


@njit(cache=True, nogil=True)
def observe_localization(state, thresholds, edges, params, queue, size, x, y, energy,
                         valid_energy, cluster_time, cluster_energy, bad_count,
                         max_energy, rep_x, rep_y, stamps, best, stamp,
                         port_state=None, port_masks=None, occupancy_records=None, occupancy_limit=0):
    """Observe one completed cluster. Scratch arrays are private to each worker.

    No writes to the original cluster queue, calibrated energies or outputs.
    A stamp identifies distinct detector pixels in O(number of hits), even in
    large clusters. Duplicate hits do not inflate the competitor multiplicity.
    """
    totals, near, margins, fractions, maps = state
    group = min(size, 5)-1
    usable = bad_count == 0 and np.isfinite(cluster_energy) and cluster_energy > 0. and np.isfinite(max_energy) and max_energy > 0.
    global_time = cluster_time + params[4]
    selected = (bad_count == 0 and np.isfinite(cluster_energy) and
                params[0] <= global_time <= params[1] and params[2] <= cluster_energy <= params[3])
    distinct = 1
    second = -np.inf
    tied = 1
    if size > 1:
        distinct = 0
        for j in range(size):
            hit = queue[j]
            p = int(y[hit])*WIDTH + int(x[hit])
            if stamps[p] != stamp:
                stamps[p] = stamp
                distinct += 1
                best[p] = -np.inf
            if valid_energy[hit] and np.isfinite(energy[hit]) and energy[hit] > best[p]:
                best[p] = energy[hit]
            if not valid_energy[hit] or not np.isfinite(energy[hit]) or energy[hit] <= 0.:
                usable = False
        # Compare the largest individual hit at each DISTINCT physical pixel.
        tied = 0
        for j in range(size):
            hit = queue[j]
            p = int(y[hit])*WIDTH + int(x[hit])
            if stamps[p] != stamp:
                continue
            stamps[p] = -stamp
            if best[p] == max_energy:
                tied += 1
            if int(x[hit]) != int(rep_x) or int(y[hit]) != int(rep_y):
                second = max(second, best[p])
    if port_state is not None:
        observe_ports(port_state, port_masks, thresholds, queue, size, x, y, energy,
                      usable, selected, max_energy, rep_x, rep_y, group)
    if occupancy_records is not None and usable and selected:
        capture_alternatives(occupancy_records, occupancy_limit, port_masks, thresholds[-1],
                             queue, size, x, y, energy, max_energy, rep_x, rep_y, stamp-1)
    competing = usable and distinct >= 2 and np.isfinite(second)
    margin = max_energy - second if competing else np.inf
    for population in range(2):
        if population == 1 and not selected:
            continue
        totals[population, group, ALL] += 1
        if distinct < size:
            totals[population, group, REPEAT] += 1
            totals[population, group, EXTRA] += size-distinct
        if not usable:
            continue
        totals[population, group, USABLE] += 1
        fraction = max_energy/cluster_energy
        if np.isfinite(fraction) and 0. <= fraction <= 1.:
            totals[population, group, FRACTION] += 1
            k = min(fractions.shape[2]-1, int(fraction*fractions.shape[2]))
            fractions[population, group, k] += 1
        if not competing:
            continue
        totals[population, group, COMPETING] += 1
        if tied >= 2:
            totals[population, group, min(tied,4)-2+TIE2] += 1
        for k in range(len(thresholds)):
            if margin <= thresholds[k]:
                near[population, group, k] += 1
        if margin >= edges[-1]:
            totals[population, group, OVERFLOW] += 1
        else:
            k = np.searchsorted(edges, margin, side='right')-1
            if 0 <= k < margins.shape[2]:
                margins[population, group, k] += 1
        if margin <= params[5]:
            maps[population, int(rep_y), int(rep_x)] += 1


class LocalizationAccumulator:
    def __init__(self, config):
        config.validate()
        self.config = config
        self.state = new_state(config)
        self.acquisitions = []
        self.ports = PortAccumulator(config.port_rois, config.thresholds, config.capture_port_occupancy) if config.port_rois is not None else None

    def merge_acquisition(self, states, acquisition_index):
        subtotal = np.zeros_like(self.state[0])
        thresholds = np.zeros_like(self.state[1])
        for state in states:
            subtotal += state[0]
            thresholds += state[1]
            for target, source in zip(self.state, state):
                target += source
        self.acquisitions.append(dict(acquisition_index=int(acquisition_index),
                                      totals=subtotal.tolist(), near_counts=thresholds.tolist()))

    def report(self):
        totals, near, margins, fractions, maps = self.state
        populations = []
        for p, name in enumerate(POPULATIONS):
            groups = []
            for g, label in enumerate(GROUPS):
                row = {field: int(totals[p,g,k]) for k,field in enumerate(FIELDS)}
                n = row['competing_distinct_pixels']
                row.update(group=label, excluded_from_energy_diagnostics=row['clusters']-row['fully_usable'],
                           exact_ties=int(near[p,g,0]), near_counts=near[p,g].tolist(),
                           near_percent_of_competing=[100*int(v)/n if n else None for v in near[p,g]],
                           near_percent_of_all_clusters=[100*int(v)/row['clusters'] if row['clusters'] else None for v in near[p,g]],
                           repeated_pixel_percent=100*row['repeated_pixel_clusters']/row['clusters'] if row['clusters'] else None)
                groups.append(row)
            populations.append(dict(population=name, groups=groups,
                total_clusters=int(totals[p,:,ALL].sum()),
                total_competing=int(totals[p,:,COMPETING].sum()),
                exact_ties=int(near[p,:,0].sum()),
                near_counts=near[p].sum(axis=0).tolist(),
                near_percent_of_competing=[100*int(v)/int(totals[p,:,COMPETING].sum()) if totals[p,:,COMPETING].sum() else None for v in near[p].sum(axis=0)],
                near_percent_of_all_clusters=[100*int(v)/int(totals[p,:,ALL].sum()) if totals[p,:,ALL].sum() else None for v in near[p].sum(axis=0)],
                margin_histogram=margins[p].tolist(), fraction_histogram=fractions[p].tolist(),
                map_total=int(maps[p].sum())))
        return dict(version=1, config=asdict(self.config), thresholds_keV=self.config.thresholds.tolist(),
                    margin_edges_keV=self.config.margin_edges.tolist(),
                    fraction_edges=np.linspace(0,1,self.config.fraction_bins+1).tolist(),
                    populations=populations, acquisitions=self.acquisitions,
                    notes=['Hit-count groups (not unique-pixel counts). Repeated hits counted separately.',
                           'Distinct physical pixels ranked by their maximum individual valid hit energy; repeated hits are not summed for localization.',
                           'Only fully usable clusters with at least two distinct pixels enter margin and tie statistics. Thresholds are inclusive; exact ties use float64 equality.',
                           'Fraction is largest individual hit divided by nominal total cluster energy. Histogram includes singlets.',
                           'Margin histogram uses [left,right) bins; overflow includes margin >= final edge. CDF is binned; threshold counts are exact.',
                           'Map locates ambiguous clusters at nominal representative pixel, not all candidates.',
                           'Selected population uses captured inclusive time/energy filters and zero unresolved bad-energy hits. Fallback-assigned energies remain included as in production.',
                           'Diagnostic thresholds are sensitivity parameters, not physical confidence intervals. No cluster is removed or repositioned.'])

    def save_report(self, path, data=None):
        report = self.report()
        if data is not None:
            report['provenance'] = dict(calibration_file=data.calibration_file,
                calibration_sha256=data.calibration_sha256, t3p_files=data.t3p_files,
                charge_window_ns=data.charge_window_ns, maximum_span_ns=data.maximum_span_ns,
                timeline_mode=data.timeline_mode, threshold_fallback=data.skirt_threshold_fallback_applied)
        # Sparse map representation; no per-photon records.
        report['ambiguity_maps'] = []
        for p, image in enumerate(self.state[4]):
            yy, xx = np.nonzero(image)
            report['ambiguity_maps'].append(dict(population=POPULATIONS[p], x=xx.tolist(),
                y=yy.tolist(), counts=image[yy,xx].tolist()))
        with open(path, 'w', encoding='utf-8') as handle:
            json.dump(report, handle, indent=2, allow_nan=False)
