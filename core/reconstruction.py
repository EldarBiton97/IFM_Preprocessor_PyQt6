"""Orchestrate the original Timepix3 acquisition-to-photon pipeline.

The numerical and ordering behavior of process_dataset is copied unchanged
from the v1.4.1 monolithic preprocessor. It calls the independently extracted
modules rather than reimplementing their work.

Important chronological sequence for each .t3p file:
  1. Read and unwrap raw pixel ToA per chip, then sort the pixel hits.
  2. Calibrate pixel energies and reconstruct charge-sharing clusters.
  3. Assign the file's contiguous-exposure or wall-clock offset to the
     cluster's earliest ToA; never merge clusters between acquisitions.
  4. Concatenate acquisitions and stable-sort reconstructed photon timestamps.

No unrecorded time gap is invented. The selectable acquisition offsets are
computed by t3p_reader.selected_acquisitions exactly as in the original code.
"""

from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path

import numpy as np
from numba import get_num_threads

from .calibration import load_calibration_matrices
from .charge_sharing import cluster_charge_sharing, default_cpu_workers
from .models import ProcessedData
from analysis.localization_diagnostics import LocalizationAccumulator
from .t3p_reader import load_advacam_t3p, selected_acquisitions
from analysis.timing_diagnostics import (
    NEIGHBOR_DT_BINS,
    NEIGHBOR_DT_FINE_BINS,
    NEIGHBOR_DT_MAX_NS,
    PhotonTimingAccumulator,
    estimate_recommended_charge_window_ns,
)


def sha256_file(path: str, block_size: int = 1 << 20) -> str:
    """Record the exact calibration XML identity in the output metadata."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(block_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def process_dataset(
    folder,
    calibration_file,
    charge_window_ns,
    maximum_span_ns,
    progress_callback=None,
    cpu_workers=None,
    selected_files=None,
    timeline_mode="contiguous",
    use_threshold_fallback=True,
    photon_timing_config=None,
    localization_config=None,
):
    """Reconstruct photon arrays from the chosen raw .t3p acquisitions.

    ``charge_window_ns`` and ``maximum_span_ns`` control neighbor-cluster
    reconstruction. ``timeline_mode`` determines how separate acquisitions
    are aligned, without changing the intra-file timestamps or clusters.

    All reconstructed per-file arrays are collected into ``ProcessedData``;
    energy/time filters for the plots and HDF5 export are applied later.

    This function keeps the original order of expensive operations and the
    original stable final chronological sort (if files need reordering).
    """
    if (
        not np.isfinite(charge_window_ns)
        or charge_window_ns <= 0
        or maximum_span_ns < charge_window_ns
    ):
        raise ValueError(
            "Use a positive charge window and a maximum span at least as large."
        )
    if not np.isfinite(maximum_span_ns):
        raise ValueError("Maximum cluster span must be finite.")
    cpu_workers = (
        min(default_cpu_workers(), get_num_threads())
        if cpu_workers is None
        else cpu_workers
    )
    if cpu_workers < 1:
        raise ValueError("CPU workers must be at least one.")
    photon_timing = (PhotonTimingAccumulator(photon_timing_config, maximum_span_ns)
                     if photon_timing_config is not None else None)
    localization = (LocalizationAccumulator(localization_config)
                    if localization_config is not None else None)
    progress = progress_callback or (lambda message: None)
    acquisitions = selected_acquisitions(
        folder, selected_files, timeline_mode=timeline_mode
    )
    progress("Loading detector calibration...")
    calibration = load_calibration_matrices(calibration_file)
    columns = [[] for _ in range(9)]
    acquisition_ids, provenance = [], []
    active_starts, active_ends = [], []
    total_dt_counts = np.zeros(NEIGHBOR_DT_BINS, dtype=np.int64)
    total_dt_fine_counts = np.zeros(NEIGHBOR_DT_FINE_BINS, dtype=np.int64)
    parse_seconds = reconstruction_seconds = 0.0
    span_rejections = 0
    previous_event_end = None
    clip_to_duration = timeline_mode == "contiguous"

    for i, acquisition in enumerate(acquisitions):
        path = acquisition["path"]
        progress(
            f"Parsing selected acquisition {i + 1}/{len(acquisitions)}: {Path(path).name}"
        )
        started = time.perf_counter()
        duration = (
            float(acquisition["duration"])
            if acquisition["duration"] is not None
            else None
        )
        raw_time, raw_tot, raw_matrix, diagnostics = load_advacam_t3p(
            path, duration, clip_to_duration=clip_to_duration
        )
        parse_seconds += time.perf_counter() - started
        offset = acquisition["offset_s"]
        if (
            len(raw_time)
            and previous_event_end is not None
            and offset + raw_time[0] < previous_event_end
        ):
            raise ValueError("Acquisition event windows overlap after alignment.")
        if len(raw_time):
            previous_event_end = offset + raw_time[-1]

        active_starts.append(offset)
        active_ends.append(
            offset + duration
            if duration is not None
            else (offset + raw_time[-1] if len(raw_time) else offset)
        )

        for warning in diagnostics["warnings"]:
            progress(f"TIMING REVIEW ({Path(path).name}): {warning}")
        progress(
            f"Calibrating and clustering {len(raw_time):,} pixels in {Path(path).name}..."
        )
        started = time.perf_counter()
        fallback_keV = (
            acquisition["threshold_keV"] if use_threshold_fallback else 0.0
        )
        calibration_audit = {}
        result = cluster_charge_sharing(
            raw_time,
            raw_tot,
            raw_matrix,
            *calibration,
            charge_window_ns * 1e-9,
            maximum_span_ns * 1e-9,
            cpu_workers=cpu_workers,
            fallback_threshold_keV=fallback_keV,
            photon_timing=photon_timing,
            diagnostic_offset_s=offset,
            diagnostic_acquisition_index=i,
            nominal_threshold_keV=acquisition["threshold_keV"],
            calibration_audit_out=calibration_audit,
            localization=localization,
        )
        reconstruction_seconds += time.perf_counter() - started
        calibration_audit["threshold_source"] = (
            "Acquisition .info Threshold" if "Threshold" in acquisition["fields"]
            else "Default 5 keV (not recorded in .info)"
        )
        progress(f"Calibration {Path(path).name}: "
                 f"{calibration_audit['failed']:,} failed, "
                 f"{calibration_audit['fallback_assigned']:,} fallback, "
                 f"{calibration_audit['successful_below_threshold']:,} below threshold")
        progress(f"Quadratic roots {Path(path).name}: "
                 f"{calibration_audit['negative_discriminant']:,} negative discriminants, "
                 f"{calibration_audit['both_distinct_roots_admissible']:,} distinct admissible pairs, "
                 f"{calibration_audit['neither_root_admissible']:,} neither admissible")
        del raw_time, raw_tot, raw_matrix
        result = list(result)
        # Cluster on local detector time; never merge pixels from separate acquisitions.
        result[2] = result[2] + offset
        for parts, array in zip(columns, result[:9]):
            parts.append(array)
        acquisition_ids.append(np.full(len(result[2]), i, dtype=np.uint32))
        span_rejections += int(result[9])
        total_dt_counts += result[10]
        total_dt_fine_counts += result[11]
        provenance.append(
            dict(
                filename=Path(path).name,
                info_file=acquisition["info_file"],
                start_time=(
                    str(acquisition["start"])
                    if acquisition["start"] is not None
                    else None
                ),
                offset_s=offset,
                contiguous_offset_s=acquisition["contiguous_offset_s"],
                wall_clock_offset_s=acquisition["wall_clock_offset_s"],
                configured_duration_s=duration,
                threshold_keV=acquisition["threshold_keV"],
                metadata=acquisition["fields"],
                diagnostics=diagnostics,
                calibration_audit=calibration_audit,
            )
        )

    arrays = [np.concatenate(parts) for parts in columns]
    acquisition_index = np.concatenate(acquisition_ids)
    if len(arrays[2]) > 1 and np.any(np.diff(arrays[2]) < 0):
        order = np.argsort(arrays[2], kind="mergesort")
        arrays = [array[order] for array in arrays]
        acquisition_index = acquisition_index[order]
    x, y, toa, energy, tot, sizes, bad, spans, chips = arrays

    dt_edges_ns = np.linspace(0.0, NEIGHBOR_DT_MAX_NS, NEIGHBOR_DT_BINS + 1)
    recommended_window_ns = estimate_recommended_charge_window_ns(
        dt_edges_ns, total_dt_counts, default_ns=150.0
    )

    progress(
        f"Complete: {len(toa):,} photons from {len(acquisitions)} selected acquisitions."
    )
    return ProcessedData(
        x=x,
        y=y,
        toa_s=toa,
        energy_keV=energy,
        tot_sum=tot,
        cluster_size=sizes,
        bad_energy_pixels=bad,
        cluster_span_ns=spans,
        chip_id=chips,
        px5_toa_s=np.array([], dtype=np.float64),
        source_folder=str(Path(acquisitions[0]["path"]).parent),
        t3p_files=[a["path"] for a in acquisitions],
        h5_files=[],
        raw_counts_by_file=np.asarray(
            [a["diagnostics"]["valid_pixel_records"] for a in provenance],
            dtype=np.int64,
        ),
        file_sizes_bytes=np.asarray(
            [a["diagnostics"]["file_size_bytes"] for a in provenance],
            dtype=np.int64,
        ),
        heartbeat_records_by_file=np.zeros(len(acquisitions), dtype=np.int64),
        heartbeat_anchors_by_file=np.zeros(len(acquisitions), dtype=np.int64),
        h5_durations_s=np.array([], dtype=np.float64),
        raw_pixel_events=sum(
            a["diagnostics"]["valid_pixel_records"] for a in provenance
        ),
        rejected_geometry_records=0,
        span_rejected_links=span_rejections,
        charge_window_ns=charge_window_ns,
        maximum_span_ns=maximum_span_ns,
        calibration_file=os.path.abspath(calibration_file),
        calibration_sha256=sha256_file(calibration_file),
        t3p_seconds=parse_seconds,
        reconstruction_seconds=reconstruction_seconds,
        cpu_workers=cpu_workers,
        acquisition_index=acquisition_index,
        acquisition_metadata=provenance,
        timeline_mode=timeline_mode,
        skirt_threshold_fallback_applied=bool(use_threshold_fallback),
        neighbor_dt_edges_ns=dt_edges_ns,
        neighbor_dt_counts=total_dt_counts,
        neighbor_dt_fine_counts=total_dt_fine_counts,
        recommended_charge_window_ns=recommended_window_ns,
        active_window_starts_s=np.asarray(active_starts, dtype=np.float64),
        active_window_ends_s=np.asarray(active_ends, dtype=np.float64),
        photon_timing=photon_timing,
        localization=localization,
    )
