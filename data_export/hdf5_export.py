"""Export preprocessed photon events and QC metadata to HDF5.

The HDF5 structure and selection criteria are preserved from the original
v1.4.1 program. This module does not parse .t3p packets or reconstruct
charge-sharing clusters; it only exports an already-reconstructed ProcessedData.

Only photons in the chosen inclusive time window, with fully calibrated finite
summed energies inside the chosen inclusive energy window, are exported.
Energy histogram bin widths affect QC plot data but not photon energies.

The original output is first written to a temporary .partial file and moved
into place only after successful completion.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone

import h5py
import numpy as np

from core.models import ProcessedData
from analysis.histograms import compute_qc
from analysis.timing_diagnostics import NEIGHBOR_DT_FINE_STEP_NS
from core.calibration import summarize_calibration_audits

APP_NAME = "IFM One-Time Preprocessor"
APP_VERSION = "1.4.1"
FORMAT_NAME = "IFM parsed photon events"
FORMAT_VERSION = "1.1"


def _create_slice_dataset(
    group,
    name,
    source,
    first,
    last,
    dtype,
    units,
    description,
    progress_callback=None,
    selection_mask=None,
):
    """Write a time slice in bounded chunks, optionally selecting photon rows."""
    source_count = max(0, last - first)
    if selection_mask is None:
        count = source_count
    else:
        selection_mask = np.asarray(selection_mask)
        if selection_mask.dtype != np.bool_ or selection_mask.shape != (source_count,):
            raise ValueError(
                "Selection mask must be boolean and match the source slice"
            )
        count = int(np.count_nonzero(selection_mask))
    if count == 0:
        dataset = group.create_dataset(name, shape=(0,), dtype=dtype)
    else:
        chunk_length = min(1_000_000, count)
        dataset = group.create_dataset(
            name,
            shape=(count,),
            dtype=dtype,
            chunks=(chunk_length,),
            compression="lzf",
            shuffle=True,
        )
        output_start = 0
        for slice_start in range(0, source_count, 1_000_000):
            slice_stop = min(source_count, slice_start + 1_000_000)
            values = source[first + slice_start : first + slice_stop]
            if selection_mask is not None:
                values = values[selection_mask[slice_start:slice_stop]]
            output_stop = output_start + len(values)
            if output_stop > output_start:
                dataset[output_start:output_stop] = values
            output_start = output_stop
            if progress_callback is not None:
                progress_callback(name, slice_stop / source_count)
    dataset.attrs["units"] = units
    dataset.attrs["description"] = description
    return dataset


def export_processed_hdf5(
    output_path: str,
    data: ProcessedData,
    dataset_label: str,
    start_s: float,
    end_s: float,
    timeline_bin_s: float,
    energy_min_keV: float,
    energy_max_keV: float,
    energy_bin_width_keV: float = 1.0 / 3.0,
    neighbor_dt_bin_width_ns: float = 2.0,
    progress_callback=None,
):
    """Write the selected reconstructed photons and matching QC histograms.

    This preserves the original HDF5 groups, dataset names and attributes.
    Returned metadata includes the export count, file size, and output paths.
    """
    started = time.perf_counter()
    qc = compute_qc(
        data,
        start_s,
        end_s,
        timeline_bin_s,
        energy_min_keV,
        energy_max_keV,
        energy_bin_width_keV=energy_bin_width_keV,
        neighbor_dt_bin_width_ns=neighbor_dt_bin_width_ns,
    )
    first, last = qc["first"], qc["last"]
    selection_mask = qc["selection_mask"]
    exported_photons = qc["selected_photons"]
    px5_first = int(np.searchsorted(data.px5_toa_s, start_s, side="left"))
    px5_last = int(np.searchsorted(data.px5_toa_s, end_s, side="right"))
    temporary_path = output_path + ".partial"

    if os.path.exists(temporary_path):
        os.remove(temporary_path)

    def field_progress(field, fraction):
        if progress_callback is not None:
            progress_callback(f"Writing {field}: {fraction:.0%}")

    with h5py.File(temporary_path, "w") as handle:
        handle.attrs["format_name"] = FORMAT_NAME
        handle.attrs["format_version"] = FORMAT_VERSION
        handle.attrs["preprocessor_name"] = APP_NAME
        handle.attrs["preprocessor_version"] = APP_VERSION
        handle.attrs["created_utc"] = datetime.now(timezone.utc).isoformat()
        handle.attrs["dataset_label"] = dataset_label
        handle.attrs["source_folder"] = data.source_folder
        handle.attrs["calibration_file"] = data.calibration_file
        handle.attrs["calibration_sha256"] = data.calibration_sha256
        handle.attrs["charge_sharing_window_ns"] = data.charge_window_ns
        handle.attrs["maximum_cluster_span_ns"] = data.maximum_span_ns
        handle.attrs["recommended_charge_sharing_window_ns"] = (
            data.recommended_charge_window_ns
        )
        handle.attrs["skirt_threshold_fallback_applied"] = (
            data.skirt_threshold_fallback_applied
        )
        handle.attrs["timeline_alignment_mode"] = data.timeline_mode
        handle.attrs["export_time_start_s"] = start_s
        handle.attrs["export_time_end_s"] = end_s
        handle.attrs["energy_filter_applied"] = True
        handle.attrs["export_energy_min_keV"] = energy_min_keV
        handle.attrs["export_energy_max_keV"] = energy_max_keV
        handle.attrs["export_energy_bounds_inclusive"] = True
        handle.attrs["require_fully_calibrated_clusters"] = True
        handle.attrs["raw_pixel_events"] = data.raw_pixel_events
        handle.attrs["reconstructed_photons_before_time_cut"] = len(data.toa_s)
        handle.attrs["reconstructed_photons_in_time_window"] = qc["time_window_photons"]
        handle.attrs["excluded_invalid_energy_photons"] = qc["invalid_energy_photons"]
        handle.attrs["excluded_out_of_range_photons"] = qc["out_of_range_photons"]
        handle.attrs["exported_photons"] = exported_photons
        handle.attrs["exported_px5_events"] = px5_last - px5_first
        if len(data.toa_s):
            handle.attrs["reconstructed_toa_min_s"] = float(data.toa_s[0])
            handle.attrs["reconstructed_toa_max_s"] = float(data.toa_s[-1])
            handle.attrs["reconstructed_duration_s"] = float(
                data.toa_s[-1] - data.toa_s[0]
            )
        handle.attrs["rejected_geometry_records"] = data.rejected_geometry_records
        handle.attrs["span_rejected_neighbor_links"] = data.span_rejected_links
        if data.timeline_mode == "contiguous":
            handle.attrs["toa_reference"] = (
                "Contiguous active exposure time in seconds (0..sum(Acq time)). "
                "Local 28-bit ToA/FToA is unwrapped separately per acquisition; "
                "file k is offset by the exact sum of preceding configured durations so "
                "inter-file dead gaps are removed. Cluster ToA is earliest pixel ToA."
            )
        else:
            handle.attrs["toa_reference"] = (
                "Seconds since first selected acquisition start. Local 28-bit ToA/FToA "
                "is unwrapped separately per acquisition; offsets use .info Start time. "
                "Cluster ToA is the earliest constituent-pixel ToA."
            )
        handle.attrs["coordinate_convention"] = (
            "Global detector coordinates: x=0..511, y=0..255. "
            "Cluster position is the valid-energy pixel with maximum energy."
        )
        handle.attrs["energy_definition"] = (
            "Sum of individually calibrated constituent-pixel energies."
        )
        handle.attrs["permanent_filters"] = (
            "Timepix3 photons: inclusive ToA interval and inclusive summed-cluster "
            "energy interval; finite energy and bad_energy_pixels == 0 required. "
            "PX5: ToA interval only."
        )

        photons = handle.create_group("photons")
        _create_slice_dataset(
            photons,
            "x",
            data.x,
            first,
            last,
            np.uint16,
            "pixel",
            "Global x coordinate of representative cluster pixel",
            field_progress,
            selection_mask=selection_mask,
        )
        _create_slice_dataset(
            photons,
            "y",
            data.y,
            first,
            last,
            np.uint16,
            "pixel",
            "Global y coordinate of representative cluster pixel",
            field_progress,
            selection_mask=selection_mask,
        )
        _create_slice_dataset(
            photons,
            "toa_s",
            data.toa_s,
            first,
            last,
            np.float64,
            "s",
            "Aligned cluster Time of Arrival",
            field_progress,
            selection_mask=selection_mask,
        )
        _create_slice_dataset(
            photons,
            "energy_keV",
            data.energy_keV,
            first,
            last,
            np.float64,
            "keV",
            "Sum of all calibrated constituent-pixel energies within export limits",
            field_progress,
            selection_mask=selection_mask,
        )
        _create_slice_dataset(
            photons,
            "tot_sum",
            data.tot_sum,
            first,
            last,
            np.uint32,
            "clock ticks",
            "Sum of raw constituent-pixel ToT values",
            field_progress,
            selection_mask=selection_mask,
        )
        _create_slice_dataset(
            photons,
            "cluster_size",
            data.cluster_size,
            first,
            last,
            np.uint16,
            "pixels",
            "Number of pixels merged into the photon cluster",
            field_progress,
            selection_mask=selection_mask,
        )
        _create_slice_dataset(
            photons,
            "cluster_span_ns",
            data.cluster_span_ns,
            first,
            last,
            np.float32,
            "ns",
            "Latest minus earliest constituent-pixel ToA",
            field_progress,
            selection_mask=selection_mask,
        )
        _create_slice_dataset(
            photons,
            "bad_energy_pixels",
            data.bad_energy_pixels,
            first,
            last,
            np.uint16,
            "pixels",
            "Constituent pixels for which energy calibration failed",
            field_progress,
            selection_mask=selection_mask,
        )
        _create_slice_dataset(
            photons,
            "chip_id",
            data.chip_id,
            first,
            last,
            np.uint8,
            "index",
            "Timepix3 chip containing the representative cluster pixel",
            field_progress,
            selection_mask=selection_mask,
        )

        if data.acquisition_index is not None:
            _create_slice_dataset(
                photons,
                "acquisition_index",
                data.acquisition_index,
                first,
                last,
                np.uint32,
                "index",
                "Index into provenance/t3p_files (selected acquisitions)",
                field_progress,
                selection_mask=selection_mask,
            )

        px5 = handle.create_group("px5")
        _create_slice_dataset(
            px5,
            "toa_s",
            data.px5_toa_s,
            px5_first,
            px5_last,
            np.float64,
            "s",
            "Sparse PX5 event timestamps before manual offset",
            field_progress,
        )

        provenance = handle.create_group("provenance")
        string_dtype = h5py.string_dtype(encoding="utf-8")
        provenance.create_dataset(
            "t3p_files",
            data=np.asarray(data.t3p_files, dtype=object),
            dtype=string_dtype,
        )
        provenance.create_dataset(
            "h5_files",
            data=np.asarray(data.h5_files, dtype=object),
            dtype=string_dtype,
        )
        provenance.create_dataset("raw_pixel_counts", data=data.raw_counts_by_file)
        provenance.create_dataset("file_sizes_bytes", data=data.file_sizes_bytes)
        provenance.create_dataset(
            "heartbeat_records", data=data.heartbeat_records_by_file
        )
        provenance.create_dataset(
            "heartbeat_anchors_used", data=data.heartbeat_anchors_by_file
        )
        provenance.create_dataset("h5_durations_s", data=data.h5_durations_s)
        provenance.create_dataset(
            "active_window_starts_s", data=data.active_window_starts_s
        )
        provenance.create_dataset(
            "active_window_ends_s", data=data.active_window_ends_s
        )
        provenance.create_dataset(
            "acquisition_metadata_json",
            data=json.dumps(data.acquisition_metadata, indent=2),
            dtype=string_dtype,
        )
        calibration_summary = summarize_calibration_audits(data.acquisition_metadata)
        if calibration_summary is not None:
            provenance.create_dataset("calibration_audit_summary_json",
                data=json.dumps(calibration_summary, indent=2), dtype=string_dtype)
        configured_exposure = sum(
            max(
                0.0,
                min(end_s, a["offset_s"] + a["configured_duration_s"])
                - max(start_s, a["offset_s"]),
            )
            for a in data.acquisition_metadata
            if a["configured_duration_s"] is not None
        )
        handle.attrs["configured_exposure_in_export_window_s"] = configured_exposure
        handle.attrs["exposure_note"] = (
            "Configured acquisition-window overlap, excluding inter-acquisition gaps; "
            "not a measurement of live time or detector dead time."
        )
        handle.attrs["timing_mode"] = (
            "contiguous_restarted_acquisitions"
            if data.timeline_mode == "contiguous"
            else "trigger_free_restarted_acquisitions"
        )
        handle.attrs["timing_requires_review"] = any(
            a["diagnostics"]["warnings"] for a in data.acquisition_metadata
        )

        qc_group = handle.create_group("qc")
        qc_group.attrs["timeline_bin_s"] = timeline_bin_s
        qc_group.attrs["energy_min_keV"] = energy_min_keV
        qc_group.attrs["energy_max_keV"] = energy_max_keV
        qc_group.attrs["energy_bin_width_keV"] = energy_bin_width_keV
        qc_group.attrs["neighbor_dt_bin_width_ns"] = neighbor_dt_bin_width_ns
        qc_group.attrs["recommended_charge_window_ns"] = (
            data.recommended_charge_window_ns
        )
        qc_group.attrs["selection"] = (
            "Detector image, timeline, and energy spectra use the exported Timepix3 photons"
        )
        qc_group.attrs["time_window_photons"] = qc["time_window_photons"]
        qc_group.attrs["selected_photons"] = exported_photons
        qc_group.attrs["good_energy_photons"] = qc["good_energy_photons"]
        qc_group.attrs["good_energy_photons_definition"] = (
            "Fully calibrated, finite-energy photons in the time window, before energy limits"
        )
        qc_group.attrs["image_photons"] = qc["image_photons"]
        qc_group.create_dataset(
            "hit_map",
            data=qc["hit_map"].astype(np.uint64),
            compression="lzf",
            shuffle=True,
        )
        qc_group.create_dataset("timeline_edges_s", data=qc["timeline_edges_s"])
        qc_group.create_dataset("timeline_counts", data=qc["timeline_counts"])
        qc_group.create_dataset("energy_edges_keV", data=qc["energy_edges_keV"])
        qc_group.create_dataset("energy_counts", data=qc["energy_counts"])
        qc_group.create_dataset(
            "energy_counts_singlet", data=qc["energy_counts_singlet"]
        )
        qc_group.create_dataset(
            "energy_counts_doublet", data=qc["energy_counts_doublet"]
        )
        qc_group.create_dataset(
            "energy_counts_multiplet", data=qc["energy_counts_multiplet"]
        )
        qc_group.create_dataset(
            "neighbor_dt_edges_ns", data=qc["neighbor_dt_edges_ns"]
        )
        qc_group.create_dataset(
            "neighbor_dt_counts", data=qc["neighbor_dt_counts"]
        )
        qc_group.create_dataset(
            "neighbor_dt_fine_counts", data=data.neighbor_dt_fine_counts
        )
        qc_group.attrs["neighbor_dt_fine_step_ns"] = NEIGHBOR_DT_FINE_STEP_NS

        handle.flush()

    os.replace(temporary_path, output_path)
    report_path = output_path + ".timing_report.json"
    report_error = None
    try:
        with open(report_path, "w", encoding="utf-8") as report_file:
            json.dump(
                dict(
                    preprocessor_version=APP_VERSION,
                    timeline_alignment_mode=data.timeline_mode,
                    configured_exposure_in_export_window_s=configured_exposure,
                    recommended_charge_window_ns=data.recommended_charge_window_ns,
                    acquisitions=data.acquisition_metadata,
                    calibration_audit_summary=calibration_summary,
                ),
                report_file,
                indent=2,
            )
    except OSError as exc:
        report_error = str(exc)
    return {
        "output_path": output_path,
        "timing_report_path": report_path if report_error is None else None,
        "timing_report_error": report_error,
        "exported_photons": exported_photons,
        "time_window_photons": qc["time_window_photons"],
        "configured_exposure_s": configured_exposure,
        "energy_min_keV": energy_min_keV,
        "energy_max_keV": energy_max_keV,
        "exported_px5_events": px5_last - px5_first,
        "file_size_bytes": os.path.getsize(output_path),
        "export_seconds": time.perf_counter() - started,
    }
