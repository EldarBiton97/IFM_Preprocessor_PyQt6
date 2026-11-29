"""Timepix3 clock-rollover correction and chronological ordering.

This module is extracted from ``ifm_preprocess_linux(4).py`` (version 1.4.1).
It deliberately preserves the original rollover and timing calculations.

The order of operations is important:

    1. Read raw T3P records in their acquisition/readout order.
    2. Unwrap the 28-bit coarse ToA counter **separately for each chip**.
    3. Combine unwrapped coarse ToA with fine ToA (FToA).
    4. Sort the resulting timestamps, carrying ToT and pixel IDs with them.
    5. Only then perform charge-sharing reconstruction (in another module).

Never sort raw *wrapped* ToA values before step 2: doing so would lose the
information needed to recognize counter rollovers.

Clock terminology
-----------------
coarse ToA:
    A 28-bit counter with a period of 25 ns per tick. It wraps every
    2**28 / 40_000_000 = 6.7108864 seconds.
FToA:
    Fine time within one coarse tick, in units of 25/16 = 1.5625 ns.
local timestamp:
    Time in seconds measured relative to the beginning of one acquisition.

Combining timestamps from separate acquisitions is the responsibility of the
processing pipeline, not this module. No charge-sharing or energy-calibration
calculation belongs here.
"""

from __future__ import annotations

import numpy as np


TICK_RATE_HZ = 40_000_000.0
ROLLOVER_PERIOD_TICKS = 268_435_456.0
ROLLOVER_PERIOD_S = ROLLOVER_PERIOD_TICKS / TICK_RATE_HZ


def _unwrap_28bit_ticks(
    raw_ticks,
    period: float = ROLLOVER_PERIOD_TICKS,
    last_raw: float | None = None,
    current_cycles: int = 0,
):
    """Undo counter wraparound while retaining the recorded hit order.

    Parameters
    ----------
    raw_ticks:
        Coarse ToA values for **one chip**, in original packet order.
    period:
        Number of coarse-clock ticks in one rollover cycle.
    last_raw, current_cycles:
        Optional state for processing a subsequent chunk of the same chip.

    Returns
    -------
    unwrapped, last_raw, cycles:
        Corrected tick values and the state at the last provided hit.

    The calculations below are copied unchanged from the original program.
    A sufficiently large negative raw-counter jump is a forward rollover;
    a large positive jump is interpreted as a backward readout reorder.
    """
    raw_ticks = np.asarray(raw_ticks, dtype=np.float64)
    if raw_ticks.size == 0:
        return raw_ticks.copy(), last_raw, current_cycles

    if last_raw is not None:
        deltas = np.diff(np.insert(raw_ticks, 0, last_raw))
    else:
        deltas = np.diff(raw_ticks)

    half_period = period / 2.0
    roll_forward = (deltas < -half_period).astype(np.int64)
    roll_backward = (deltas > half_period).astype(np.int64)

    cycles = np.zeros(raw_ticks.size, dtype=np.int64)
    if last_raw is not None:
        cycles = np.cumsum(roll_forward - roll_backward) + current_cycles
    else:
        cycles[1:] = np.cumsum(roll_forward - roll_backward)
        cycles += current_cycles

    unwrapped = raw_ticks + cycles * period
    return unwrapped, float(raw_ticks[-1]), int(cycles[-1])


def reconstruct_hit_timestamps(
    coarse_toa_ticks: np.ndarray,
    fine_toa: np.ndarray,
    chip_ids: np.ndarray,
    duration_s: float | None = None,
) -> tuple[np.ndarray, dict]:
    """Convert the raw ToA/FToA fields into acquisition-local seconds.

    This function corresponds to the timing part of the original
    ``load_advacam_t3p`` function, including its existing diagnostics.

    The three input arrays must be in original T3P packet order. In
    particular, ``coarse_toa_ticks`` must **not** be sorted before this call.

    Returns
    -------
    times_s:
        Reconstructed timestamp for each input record, still in packet order.
        These timestamps are *not yet sorted*.
    diagnostics:
        Per-chip rollover statistics and the original consistency warnings.

    The timestamp conversion is:

        (unwrapped_coarse_ToA - FToA / 16) / 40_000_000

    No time-walk correction or other timing adjustment is applied.
    """
    times = np.empty(len(coarse_toa_ticks), dtype=np.float64)
    diagnostics = {"chips": {}, "warnings": []}

    expected_cycles = (
        int((duration_s * TICK_RATE_HZ) // ROLLOVER_PERIOD_TICKS)
        if duration_s is not None
        else None
    )

    for chip in np.unique(chip_ids):
        mask = chip_ids == chip
        raw = coarse_toa_ticks[mask].astype(np.float64)
        unwrapped, _, cycles = _unwrap_28bit_ticks(raw)
        times[mask] = (unwrapped - fine_toa[mask] / 16.0) / TICK_RATE_HZ
        delta = np.diff(raw)
        forward_wraps = int(np.sum(delta < -(1 << 27)))
        backward_wraps = int(np.sum(delta > (1 << 27)))
        net_wraps = forward_wraps - backward_wraps
        largest_step_s = (
            float(np.max(np.abs(np.diff(unwrapped))) / TICK_RATE_HZ)
            if len(raw) > 1
            else 0.0
        )
        diag = dict(
            records=int(mask.sum()),
            first_raw_tick=int(raw[0]),
            final_cycles=int(cycles),
            expected_cycles=expected_cycles,
            forward_wraps=forward_wraps,
            backward_wraps=backward_wraps,
            readout_reorders_at_rollover=backward_wraps,
            largest_unwrapped_step_s=largest_step_s,
        )
        diagnostics["chips"][str(int(chip))] = diag
        if raw[0] / TICK_RATE_HZ > 0.5 or largest_step_s > 0.5:
            diagnostics["warnings"].append(
                f"Chip {chip}: sparse timing interval (> 0.5 s); rollover count needs review."
            )
        if expected_cycles is not None and abs(int(cycles) - expected_cycles) > 1:
            diagnostics["warnings"].append(
                f"Chip {chip}: final rollover cycle count ({cycles}) differs from expected ({expected_cycles})."
            )
        elif net_wraps < 0:
            diagnostics["warnings"].append(
                f"Chip {chip}: net negative rollover count ({net_wraps}); inspect ordering."
            )

    if len(times):
        if times.min() < -50e-9:
            raise ValueError(
                "Reconstructed time predates acquisition start; counter ambiguity detected."
            )
        if duration_s is not None:
            if times.max() > duration_s + 0.005:
                raise ValueError(
                    "Reconstructed time exceeds the configured acquisition duration."
                )
            if times.max() < duration_s - max(1.0, duration_s * 0.01):
                diagnostics["warnings"].append(
                    "Recorded span is shorter than configured duration; exposure is unverified."
                )
    else:
        diagnostics["warnings"].append(
            "Acquisition contains no pixel records; exposure is unverified."
        )

    return times, diagnostics


def sort_pixel_hits_chronologically(
    times_s: np.ndarray,
    tot_values: np.ndarray,
    pixel_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sort corrected timestamps without losing each hit's ToT or pixel ID.

    ``mergesort`` is retained from the original parser. It is stable, meaning
    records with identical timestamps keep their original relative order.

    The result is ready to be passed to per-pixel energy calibration and the
    charge-sharing module. Each acquisition is sorted separately; stitching
    different acquisitions happens later in the processing pipeline.
    """
    order = np.argsort(times_s, kind="mergesort")
    times = times_s[order]
    tots = tot_values[order].astype(np.float64)
    ids = pixel_ids[order]
    return times, tots, ids
