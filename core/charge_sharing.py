"""Charge-sharing reconstruction for Timepix3 CdTe pixel hits.

This file isolates the original v1.4.1 reconstruction kernels, with their
calculations, Numba compilation and CPU worker behavior preserved.

Input to cluster_charge_sharing:
    Chronologically sorted hit timestamps, ToT values and matrix indices,
    plus the per-pixel XML calibration coefficients.

Algorithm, as implemented by _cluster_calibrated:
    1. Visit each not-yet-assigned valid pixel hit in timestamp order.
    2. Start a new cluster and expand it using a queue (breadth-first search).
    3. Link another hit only if it is on the same chip, in one of the eight
       neighboring pixels, within the per-link time window, and within the
       global maximum cluster time span.
    4. Accumulate individually calibrated pixel energies and raw ToT sums.
    5. Assign the cluster the earliest constituent ToA and the position of
       its highest-energy valid pixel.
    6. Count invalid-energy pixels; retain cluster metadata for later filters.

The search never links a pixel to itself and never joins hits across chips or
between separate .t3p acquisitions. Cluster sizes and representative positions
are decided by the original algorithm; no time-walk correction is introduced.

Functions from analysis/timing_diagnostics.py are observers and plot helpers;
they do not modify the cluster energy, members, or timestamp.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from numba import get_num_threads, njit, set_num_threads

from .calibration import _calibrate_pixels
from analysis.localization_diagnostics import PIXELS, new_state, observe_localization
from analysis.port_diagnostics import new_port_state
from analysis.port_occupancy import new_records, MAX_RECORDS
from analysis.timing_diagnostics import (
    _compute_neighbor_dt_histogram,
    _new_timing_state,
    _observe_photon_timing,
)


def default_cpu_workers():
    """Use physical cores available to this process on Linux."""
    try:
        allowed = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        allowed = list(range(os.cpu_count() or 1))
    cores = set()
    try:
        for cpu in allowed:
            topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
            package = (topology / "physical_package_id").read_text().strip()
            core = (topology / "core_id").read_text().strip()
            cores.add((package, core))
        return max(1, len(cores))
    except OSError:
        return max(1, len(allowed))


@njit(cache=True, nogil=True)
def _cluster_calibrated(
    time_array,
    tot_array,
    x_all,
    y_all,
    energy_all,
    chip_all,
    valid_geometry,
    valid_energy,
    time_window_s,
    maximum_span_s,
    output_x,
    output_y,
    output_time,
    output_energy,
    output_tot,
    output_size,
    output_bad_energy,
    output_span_ns,
    output_chip,
    timing_state=None,
    timing_edges=None,
    timing_parameters=None,
    localization_state=None,
    localization_thresholds=None,
    localization_edges=None,
    localization_parameters=None,
    port_state=None,
    port_masks=None,
    occupancy_records=None,
    occupancy_limit=0,
):
    """Form photon clusters from a single already-time-sorted hit array.

    ``time_window_s`` restricts each adjacent pair of linked pixels.
    ``maximum_span_s`` independently restricts the entire cluster's span.
    Clusters can therefore grow through a chain of neighboring pixels, but
    no accepted cluster may exceed the configured maximum span.

    ``output_*`` arrays are preallocated for one possible cluster per pixel.
    The function fills their first ``cluster_count`` elements and returns
    ``(cluster_count, span_rejected_links)``. The optional timing observer
    records statistics without changing the reconstruction.
    """
    event_count = len(tot_array)
    assigned = np.zeros(event_count, dtype=np.bool_)
    cluster_queue = np.empty(event_count, dtype=np.int64)
    cluster_count = 0
    span_rejected_links = 0
    # Worker-private scratch, bounded by detector size, not number of hits.
    stamps = np.zeros(PIXELS if localization_state is not None else 0, dtype=np.int64)
    best = np.empty(PIXELS if localization_state is not None else 0, dtype=np.float64)

    for seed_index in range(event_count):
        if not valid_geometry[seed_index] or assigned[seed_index]:
            continue

        assigned[seed_index] = True
        cluster_queue[0] = seed_index
        queue_head = 0
        queue_tail = 1
        cluster_energy = 0.0
        cluster_tot = 0.0
        cluster_min_time = time_array[seed_index]
        cluster_max_time = time_array[seed_index]
        bad_energy_count = 0
        maximum_energy = -1.0
        representative_x = x_all[seed_index]
        representative_y = y_all[seed_index]
        representative_chip = chip_all[seed_index]

        while queue_head < queue_tail:
            current_index = cluster_queue[queue_head]
            queue_head += 1
            current_time = time_array[current_index]

            if valid_energy[current_index]:
                current_energy = energy_all[current_index]
                cluster_energy += current_energy
                if current_energy > maximum_energy:
                    maximum_energy = current_energy
                    representative_x = x_all[current_index]
                    representative_y = y_all[current_index]
                    representative_chip = chip_all[current_index]
            else:
                bad_energy_count += 1
            cluster_tot += tot_array[current_index]

            neighbor_index = current_index - 1
            while (
                neighbor_index >= 0
                and current_time - time_array[neighbor_index] <= time_window_s
            ):
                if (
                    not assigned[neighbor_index]
                    and valid_geometry[neighbor_index]
                    and chip_all[current_index] == chip_all[neighbor_index]
                ):
                    dx = abs(x_all[current_index] - x_all[neighbor_index])
                    dy = abs(y_all[current_index] - y_all[neighbor_index])
                    if dx <= 1.0 and dy <= 1.0 and not (dx == 0.0 and dy == 0.0):
                        candidate_min = min(cluster_min_time, time_array[neighbor_index])
                        candidate_max = max(cluster_max_time, time_array[neighbor_index])
                        if candidate_max - candidate_min <= maximum_span_s:
                            assigned[neighbor_index] = True
                            cluster_queue[queue_tail] = neighbor_index
                            queue_tail += 1
                            cluster_min_time = candidate_min
                            cluster_max_time = candidate_max
                        else:
                            span_rejected_links += 1
                neighbor_index -= 1

            neighbor_index = current_index + 1
            while (
                neighbor_index < event_count
                and time_array[neighbor_index] - current_time <= time_window_s
            ):
                if (
                    not assigned[neighbor_index]
                    and valid_geometry[neighbor_index]
                    and chip_all[current_index] == chip_all[neighbor_index]
                ):
                    dx = abs(x_all[current_index] - x_all[neighbor_index])
                    dy = abs(y_all[current_index] - y_all[neighbor_index])
                    if dx <= 1.0 and dy <= 1.0 and not (dx == 0.0 and dy == 0.0):
                        candidate_min = min(cluster_min_time, time_array[neighbor_index])
                        candidate_max = max(cluster_max_time, time_array[neighbor_index])
                        if candidate_max - candidate_min <= maximum_span_s:
                            assigned[neighbor_index] = True
                            cluster_queue[queue_tail] = neighbor_index
                            queue_tail += 1
                            cluster_min_time = candidate_min
                            cluster_max_time = candidate_max
                        else:
                            span_rejected_links += 1
                neighbor_index += 1

        valid_energy_pixels = queue_tail - bad_energy_count
        output_energy[cluster_count] = (
            np.nan if valid_energy_pixels == 0 else cluster_energy
        )
        output_x[cluster_count] = representative_x
        output_y[cluster_count] = representative_y
        output_chip[cluster_count] = representative_chip
        output_tot[cluster_count] = cluster_tot
        output_time[cluster_count] = cluster_min_time
        output_size[cluster_count] = queue_tail
        output_bad_energy[cluster_count] = bad_energy_count
        output_span_ns[cluster_count] = (
            cluster_max_time - cluster_min_time
        ) * 1e9
        if timing_state is not None:
            _observe_photon_timing(
                timing_state, timing_edges, timing_parameters, cluster_queue,
                queue_tail, time_array, energy_all, chip_all, cluster_min_time,
                cluster_max_time, output_energy[cluster_count], bad_energy_count,
                cluster_count,
            )
        if localization_state is not None:
            observe_localization(
                localization_state, localization_thresholds, localization_edges,
                localization_parameters, cluster_queue, queue_tail, x_all, y_all,
                energy_all, valid_energy, cluster_min_time, output_energy[cluster_count],
                bad_energy_count, maximum_energy, representative_x, representative_y,
                stamps, best, cluster_count + 1, port_state, port_masks,
                occupancy_records, occupancy_limit,
            )
        cluster_count += 1

    return cluster_count, span_rejected_links


@njit(cache=True)
def _cluster_boundaries(times, time_window_s, workers):
    """Choose coarse slices separated by gaps that no cluster link can cross."""
    count = len(times)
    target = max(100_000, (count + workers - 1) // workers)
    boundaries = [0]
    stop = target
    while stop < count:
        if times[stop] - times[stop - 1] > time_window_s:
            boundaries.append(stop)
            stop += target
        else:
            stop += 1
    boundaries.append(count)
    return boundaries


def cluster_charge_sharing(
    time_array,
    tot_array,
    matrix_idx_array,
    calibration_a,
    calibration_b,
    calibration_c,
    calibration_t,
    time_window_s,
    maximum_span_s,
    cpu_workers=None,
    fallback_threshold_keV=0.0,
    photon_timing=None,
    diagnostic_offset_s=0.0,
    diagnostic_acquisition_index=0,
    nominal_threshold_keV=0.0,
    calibration_audit_out=None,
    localization=None,
):
    """Calibrate and reconstruct same-chip photon clusters for one acquisition.

    The input hits must already be chronologically sorted by the clock module.
    All times and window settings passed here are in seconds, not nanoseconds.
    The caller processes acquisitions separately; this routine never links
    hits across different .t3p files.

    Returns nine per-cluster arrays in this order:
      x, y, earliest_toa_s, summed_energy_keV, summed_raw_tot,
      cluster_size, invalid_energy_pixel_count, cluster_span_ns, chip_id.

    The final three return values are the number of span-rejected neighbor
    links, the original 2 ns neighbor-delta-t histogram, and its 1.5625 ns
    fine histogram. All the numerical operations below are unchanged.
    """
    workers = (
        min(default_cpu_workers(), get_num_threads())
        if cpu_workers is None
        else cpu_workers
    )
    if workers < 1:
        raise ValueError("CPU workers must be at least one.")
    previous_threads = get_num_threads()
    set_num_threads(min(workers, previous_threads))
    try:
        calibrated = _calibrate_pixels(
            tot_array,
            matrix_idx_array,
            calibration_a,
            calibration_b,
            calibration_c,
            calibration_t,
            float(fallback_threshold_keV),
            float(nominal_threshold_keV),
        )
    finally:
        set_num_threads(previous_threads)

    # Only the six original arrays enter the clustering kernel.
    from .calibration import calibration_audit
    audit_counts = calibrated[-1]
    calibrated = calibrated[:6]
    if calibration_audit_out is not None:
        calibration_audit_out.update(calibration_audit(
            audit_counts, nominal_threshold_keV, fallback_threshold_keV))
    x_all, y_all, energy_all, chip_all, valid_geometry, valid_energy = calibrated
    dt_counts, dt_fine_counts = _compute_neighbor_dt_histogram(
        time_array, x_all, y_all, chip_all, valid_geometry
    )

    count = len(tot_array)
    output = tuple(
        np.empty(count, dtype=dtype)
        for dtype in (
            np.float64,
            np.float64,
            np.float64,
            np.float64,
            np.float64,
            np.int32,
            np.int32,
            np.float64,
            np.int16,
        )
    )
    boundaries = _cluster_boundaries(time_array, time_window_s, workers)
    sections = list(zip(boundaries, boundaries[1:]))

    diagnostic_states = None
    if photon_timing is not None:
        config = photon_timing.config
        # Bound extra diagnostic memory even for unusually fine bins/many workers.
        per_state = sum(a.nbytes for a in photon_timing.state)
        if per_state * (len(sections) + 1) > 256 * 1024**2:
            raise ValueError("Timing diagnostics would exceed 256 MiB of histograms. "
                             "Use fewer/coarser energy or timing bins, or fewer CPU workers.")
        if not np.isclose(photon_timing.maximum_span_ns, maximum_span_s * 1e9, rtol=1e-12, atol=0):
            raise ValueError("Diagnostic maximum span must match the reconstruction maximum span.")
        diagnostic_states = [_new_timing_state(config, photon_timing.maximum_span_ns)
                             for _ in sections]
        timing_edges = np.asarray(config.energy_edges_keV, dtype=np.float64)
        timing_parameters = np.asarray((config.start_s, config.end_s,
            config.energy_min_keV, config.energy_max_keV, config.histogram_step_ns,
            diagnostic_offset_s, fallback_threshold_keV), dtype=np.float64)

    localization_states = None
    port_states = None
    occupancy_states = None
    occupancy_limit = 0
    if localization is not None:
        config = localization.config
        per_state = sum(a.nbytes for a in localization.state)
        scratch = PIXELS * 16
        if localization.ports is not None:
            per_state += sum(a.nbytes for a in localization.ports.state)
        if per_state * (len(sections)+1) + scratch * len(sections) > 256 * 1024**2:
            raise ValueError("Localization diagnostics exceed 256 MiB of aggregate/scratch arrays. Use fewer workers or coarser bins.")
        localization_states = [new_state(config) for _ in sections]
        localization_thresholds = config.thresholds
        localization_edges = config.margin_edges
        localization_parameters = config.parameters(diagnostic_offset_s)
        if localization.ports is not None:
            port_states = [new_port_state(localization_thresholds) for _ in sections]
            if localization.ports.occupancy is not None:
                occupancy_states = [new_records() for _ in sections]
                occupancy_limit = (MAX_RECORDS-localization.ports.occupancy.record_count)//len(sections)

    def reconstruct(section):
        span = slice(*section)
        optional = (None, None, None) if diagnostic_states is None else (
            diagnostic_states[section_indices[section]], timing_edges, timing_parameters)
        loc_optional = () if localization_states is None else (
            localization_states[section_indices[section]], localization_thresholds,
            localization_edges, localization_parameters)
        port_optional = () if port_states is None else (port_states[section_indices[section]], localization.ports.masks)
        occupancy_optional = () if occupancy_states is None else (occupancy_states[section_indices[section]], occupancy_limit)
        return _cluster_calibrated(
            time_array[span],
            tot_array[span],
            *(column[span] for column in calibrated),
            time_window_s,
            maximum_span_s,
            *(column[span] for column in output),
            *optional,
            *loc_optional,
            *port_optional,
            *occupancy_optional,
        )

    section_indices = {section: i for i, section in enumerate(sections)}
    if len(sections) == 1:
        result = [reconstruct(sections[0])]
    else:
        with ThreadPoolExecutor(max_workers=len(sections)) as pool:
            result = list(pool.map(reconstruct, sections))

    if diagnostic_states is not None:
        before_counts = photon_timing.state[0].sum(axis=1).copy()
        for state in diagnostic_states:
            photon_timing.merge_section(state, diagnostic_acquisition_index, diagnostic_offset_s)
        photon_timing.acquisitions.append(
            (photon_timing.state[0].sum(axis=1) - before_counts).tolist())
    if localization_states is not None:
        localization.merge_acquisition(localization_states, diagnostic_acquisition_index)
        if port_states is not None:
            localization.ports.merge_acquisition(port_states, diagnostic_acquisition_index)
            if occupancy_states is not None:
                localization.ports.occupancy.merge(diagnostic_acquisition_index, occupancy_states,
                                                   [r[0] for r in result])
    written = rejected = 0
    for (start, _), (clusters, span_rejections) in zip(sections, result):
        if written != start:
            for column in output:
                column[written : written + clusters] = column[start : start + clusters]
        written += clusters
        rejected += span_rejections
    return (*(column[:written] for column in output), rejected, dt_counts, dt_fine_counts)
