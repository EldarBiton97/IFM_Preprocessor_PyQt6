"""Shared data structures for the modular Timepix3 preprocessor.

ProcessedData is copied from the original v1.4.1 program with the same fields
and defaults. It holds reconstructed photon arrays, per-acquisition provenance,
charge-sharing diagnostics, and selection metadata.

The data class does no scientific calculation. Plotting and exporting modules
will read the fields without modifying the stored photon reconstruction.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from analysis.localization_diagnostics import LocalizationAccumulator
from analysis.timing_diagnostics import (
    NEIGHBOR_DT_BINS,
    NEIGHBOR_DT_FINE_BINS,
    NEIGHBOR_DT_MAX_NS,
    PhotonTimingAccumulator,
)


@dataclass
class ProcessedData:
    """Per-photon results and provenance retained after all acquisitions."""
    x: np.ndarray
    y: np.ndarray
    toa_s: np.ndarray
    energy_keV: np.ndarray
    tot_sum: np.ndarray
    cluster_size: np.ndarray
    bad_energy_pixels: np.ndarray
    cluster_span_ns: np.ndarray
    chip_id: np.ndarray
    px5_toa_s: np.ndarray
    source_folder: str
    t3p_files: list[str]
    h5_files: list[str]
    raw_counts_by_file: np.ndarray
    file_sizes_bytes: np.ndarray
    heartbeat_records_by_file: np.ndarray
    heartbeat_anchors_by_file: np.ndarray
    h5_durations_s: np.ndarray
    raw_pixel_events: int
    rejected_geometry_records: int
    span_rejected_links: int
    charge_window_ns: float
    maximum_span_ns: float
    calibration_file: str
    calibration_sha256: str
    t3p_seconds: float = 0.0
    reconstruction_seconds: float = 0.0
    cpu_workers: int = 1
    acquisition_index: np.ndarray | None = None
    acquisition_metadata: list = field(default_factory=list)
    timeline_mode: str = "contiguous"
    skirt_threshold_fallback_applied: bool = True
    neighbor_dt_edges_ns: np.ndarray = field(
        default_factory=lambda: np.linspace(0.0, NEIGHBOR_DT_MAX_NS, NEIGHBOR_DT_BINS + 1)
    )
    neighbor_dt_counts: np.ndarray = field(
        default_factory=lambda: np.zeros(NEIGHBOR_DT_BINS, dtype=np.int64)
    )
    neighbor_dt_fine_counts: np.ndarray = field(
        default_factory=lambda: np.zeros(NEIGHBOR_DT_FINE_BINS, dtype=np.int64)
    )
    recommended_charge_window_ns: float = 150.0
    active_window_starts_s: np.ndarray = field(
        default_factory=lambda: np.array([], dtype=np.float64)
    )
    active_window_ends_s: np.ndarray = field(
        default_factory=lambda: np.array([], dtype=np.float64)
    )
    photon_timing: PhotonTimingAccumulator | None = None
    localization: LocalizationAccumulator | None = None
