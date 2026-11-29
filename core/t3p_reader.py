"""Read AdvaPIX Timepix3 ``.t3p`` acquisitions and their ``.info`` metadata.

This module contains the file-reading portion of the original
``ifm_preprocess_linux(4).py`` preprocessor. It deliberately preserves the
original binary layout, input validation, file-selection rules, and return
values. Clock reconstruction lives in :mod:`.clock`.

For each selected acquisition, the workflow is:

    1. Read the 16-byte records and reject unexpected/corrupt layouts.
    2. Extract the pixel IDs, raw ToA, FToA, and ToT fields.
    3. Ask ``clock.py`` to unwrap the ToA counter independently for each chip.
    4. Sort all hits by the *corrected* timestamp (ToT and pixel IDs follow).
    5. Optionally clip the selected acquisition to its configured duration.

No charge-sharing clusters or photon energies are calculated in this file.
Those operations will receive the sorted ``(times, tots, pixel_ids)`` arrays.
"""

from __future__ import annotations

import os
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path

import numpy as np

from .clock import reconstruct_hit_timestamps, sort_pixel_hits_chronologically


# The verified trigger-free AdvaPIX format contains one 16-byte record per hit.
# Byte order is little-endian for the multi-byte integer fields.
T3P_RECORD_DTYPE = np.dtype(
    [
        ("matrixIdx", "<u4"),  # Global pixel index, 0..131071 (two 256x256 chips)
        ("toa", "<u8"),        # Raw 28-bit coarse Time of Arrival
        ("overflow", "u1"),  # Verified format flag; equals the chip number
        ("ftoa", "u1"),      # Fine Time of Arrival
        ("tot", "<u2"),       # Raw Time over Threshold, in counter ticks
    ]
)
T3P_RECORD_BYTES = 16


def natural_sort_key(value: str):
    """Sort numbers in names numerically (e.g. ``r2`` before ``r10``).

    This is the unchanged sorting rule from the original preprocessor.
    """
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", value)
    ]


def acquisition_file_key(path):
    """Order acquisitions according to their ``r0``, ``r1``, ... labels.

    The original filename convention is preserved, including its fallback
    to natural name sorting when a filename does not contain an ``rN`` part.
    """
    name = Path(path).name
    match = re.search(r"(?i)^(.*?)[_-]r(\d+)(.*)\.t3p$", name)
    return (
        (
            natural_sort_key(match.group(1)),
            int(match.group(2)),
            natural_sort_key(match.group(3)),
        )
        if match
        else (natural_sort_key(name), -1, [])
    )


def selected_acquisitions(folder, selected_files=None, timeline_mode="contiguous"):
    """Find and describe the acquisitions to process, in ``rN`` order.

    Parameters
    ----------
    folder:
        Directory holding the acquisition files.
    selected_files:
        Optional explicit subset. When omitted, all ``.t3p`` files in the
        folder are selected. A single ``r1`` file or a subset such as
        ``r2`` through ``r4`` can therefore be processed independently.
    timeline_mode:
        ``"contiguous"`` places acquisition blocks back-to-back using their
        configured durations. ``"wall_clock"`` uses the start times in the
        ``.info`` files and retains inter-acquisition gaps.

    Returns
    -------
    list[dict]:
        Each entry contains its file path, parsed metadata, threshold, and
        the offsets calculated using the original alignment rules.

    This only calculates file offsets. It does *not* apply them to hit times:
    the processing pipeline applies an offset after clustering each file.
    """
    if timeline_mode not in ("contiguous", "wall_clock"):
        raise ValueError("timeline_mode must be 'contiguous' or 'wall_clock'")
    paths = (
        [
            p
            for p in Path(folder).iterdir()
            if p.is_file() and p.suffix.lower() == ".t3p"
        ]
        if selected_files is None
        else [Path(p) for p in selected_files]
    )
    paths = sorted(set(p.resolve() for p in paths), key=acquisition_file_key)
    if not paths:
        raise ValueError("Select at least one .t3p file.")
    if any(not p.is_file() or p.suffix.lower() != ".t3p" for p in paths):
        raise ValueError("The selection contains a missing or non-T3P file.")
    if len({p.parent for p in paths}) != 1:
        raise ValueError("Select acquisitions from the same dataset folder.")

    rows = []
    for path in paths:
        info = Path(str(path) + ".info")
        fields = {}
        if info.exists():
            lines = info.read_text(encoding="utf-8-sig").splitlines()
            for i, line in enumerate(lines):
                match = re.match(r'^"([^"\r\n]+)"\s*\(', line.strip())
                if match and i + 2 < len(lines):
                    fields[match.group(1)] = lines[i + 2].strip()

        def decimal_field(key):
            if key not in fields:
                return None
            try:
                value = Decimal(fields[key])
            except InvalidOperation as exc:
                raise ValueError(f"{info.name}: invalid {key}") from exc
            if not value.is_finite():
                raise ValueError(f"{info.name}: nonfinite {key}")
            return value

        start = decimal_field("Start time")
        duration = decimal_field("Acq time")
        threshold = decimal_field("Threshold")
        if duration is not None and duration <= 0:
            raise ValueError(f"{info.name}: acquisition duration must be positive.")
        if len(paths) > 1 and (start is None or duration is None):
            raise ValueError(
                f"{info.name}: Start time and Acq time are required to combine acquisitions."
            )
        rows.append(
            dict(
                path=str(path),
                info_file=str(info),
                start=start,
                duration=duration,
                threshold_keV=float(threshold) if threshold is not None else 5.0,
                fields=fields,
            )
        )

    boards = {r["fields"].get("ChipboardID") for r in rows} - {None}
    if len(boards) > 1:
        raise ValueError("Selected metadata refer to different detector boards.")
    for previous, current in zip(rows, rows[1:]):
        delta = current["start"] - previous["start"]
        if delta <= 0:
            raise ValueError(
                "Acquisition starts do not increase in r-number order. "
                "Continuous file fragments need a different mode; no reset was guessed."
            )
        if delta < previous["duration"]:
            raise ValueError(
                "Acquisition metadata overlap: "
                + Path(previous["path"]).name
                + " and "
                + Path(current["path"]).name
                + ". An interrupted acquisition or incorrect metadata needs inspection."
            )

    origin = rows[0]["start"]
    cumulative_duration = Decimal("0")
    for row in rows:
        wall_offset = float(row["start"] - origin) if origin is not None else 0.0
        contig_offset = float(cumulative_duration)
        row["wall_clock_offset_s"] = wall_offset
        row["contiguous_offset_s"] = contig_offset
        row["offset_s"] = (
            contig_offset if timeline_mode == "contiguous" else wall_offset
        )
        if row["duration"] is not None:
            cumulative_duration += row["duration"]
    return rows


def load_advacam_t3p(filepath, duration_s=None, clip_to_duration=False):
    """Read one acquisition into chronologically sorted Timepix3 pixel hits.

    The original function signature and four-item return value are preserved:

        times_s, tot_values, matrix_indices, diagnostics

    ``times_s`` is acquisition-local. ``tot_values`` contains *raw pixel ToT*,
    not calibrated energy. ``matrix_indices`` identifies each physical pixel.

    This file performs format checks; the rollover and sorting operations are
    delegated to ``clock.py``. No photon clustering happens here.
    """
    before = os.stat(filepath)
    if before.st_size % T3P_RECORD_BYTES:
        raise ValueError(
            f"{Path(filepath).name}: incomplete binary record or embedded text. "
            "This mode requires trigger-free 16-byte records."
        )
    records = np.fromfile(filepath, dtype=T3P_RECORD_DTYPE)
    after = os.stat(filepath)
    if before.st_size != after.st_size or before.st_mtime_ns != after.st_mtime_ns:
        raise ValueError(
            "Acquisition file changed during reading. Wait until acquisition finishes."
        )
    if len(records) * T3P_RECORD_BYTES != before.st_size:
        raise ValueError("Could not read the complete acquisition file.")
    if np.any(records["matrixIdx"] >= 131072):
        raise ValueError(
            "Unexpected pixel index, trigger record, or corrupt binary layout; no records discarded."
        )
    if np.any(records["toa"] >= (1 << 28)) or np.any(records["ftoa"] > 31):
        raise ValueError(
            "Unexpected ToA/FToA field: this mode is for the verified 28-bit AdvaPIX data."
        )
    ids = records["matrixIdx"].astype(np.uint32)
    chips = ids // 65536
    if np.any(records["overflow"] != chips) or np.any(records["tot"] > 1023):
        raise ValueError(
            "Unexpected flag/ToT field or special record; inspect this acquisition before processing."
        )

    diagnostics = dict(
        file_size_bytes=before.st_size,
        valid_pixel_records=len(records),
        clipped_tail_records=0,
        rejected_geometry_records=0,
        heartbeat_records=0,
        heartbeat_anchors=0,
        chips={},
        warnings=[],
    )

    # Pass the ORIGINAL packet order to clock.py. That module unwraps each
    # chip's counter and reconstructs fine timestamps *before* sorting.
    times, clock_diagnostics = reconstruct_hit_timestamps(
        records["toa"], records["ftoa"], chips, duration_s
    )
    diagnostics["chips"] = clock_diagnostics["chips"]
    diagnostics["warnings"] = clock_diagnostics["warnings"]

    times, tots, ids = sort_pixel_hits_chronologically(
        times, records["tot"], ids
    )

    # In contiguous stitching mode, clamp each acquisition strictly to [0, duration_s)
    # so consecutive 300.0 s blocks never overlap due to sub-millisecond gate closure tails.
    if clip_to_duration and duration_s is not None and len(times):
        in_window = (times >= 0.0) & (times < duration_s)
        clipped = int(len(times) - np.count_nonzero(in_window))
        diagnostics["clipped_tail_records"] = clipped
        if clipped > 0:
            times = times[in_window]
            tots = tots[in_window]
            ids = ids[in_window]

    diagnostics["timing_status"] = (
        "requires_review" if diagnostics["warnings"] else "consistency_checks_passed"
    )
    diagnostics["limitation"] = (
        "Modulo counters alone cannot exclude missed full cycles during silent intervals."
    )
    return times, tots, ids, diagnostics
