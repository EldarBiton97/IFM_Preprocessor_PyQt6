"""Turn Timepix3 pixel ToT values into calibrated pixel energies.

This module extracts the original energy-calibration calculations from
``ifm_preprocess_linux(4).py`` (version 1.4.1). Their mathematical operations
and Numba parallelization are deliberately unchanged.

Two different energies must not be confused:

* **Pixel energy** is calculated here from a single hit's raw ToT and that
  pixel's four detector-calibration coefficients.
* **Photon energy** is calculated later in ``charge_sharing.py`` by adding the
  calibrated energies of all pixels assigned to the same photon cluster.

The calibration model encoded by the original inversion is

    ToT(E) = a*E + b - c/(E - t)

Each physical pixel has its own ``a``, ``b``, ``c``, and ``t`` values, stored
under ``caliba``, ``calibb``, ``calibc``, and ``calibt`` in the detector XML.
The original program treats the recovered ``E`` as energy in keV.

Important: this module does not modify timestamps, merge charge-sharing
hits, apply time-walk corrections, or impose the final photon-energy range.
"""

from __future__ import annotations

import base64
import xml.etree.ElementTree as ET

import numpy as np
from numba import njit, prange


def load_calibration_matrices(xml_filepath: str):
    """Read the four per-pixel calibration coefficient arrays from XML.

    The original file may contain several XML tags per coefficient. Each tag
    stores base64-encoded float64 values; the arrays are concatenated in XML
    order. Pixel index ``matrixIdx`` selects the same index in each array.

    Returns ``(a, b, c, t)`` as four NumPy arrays, in exactly that order.
    """
    tree = ET.parse(xml_filepath)
    root = tree.getroot()
    matrices = {}
    for parameter in ("caliba", "calibb", "calibc", "calibt"):
        tags = root.findall(f".//{parameter}")
        if not tags:
            raise ValueError(f"Calibration XML contains no {parameter} entries")
        arrays = [
            np.frombuffer(base64.b64decode(tag.text.strip()), dtype=np.float64)
            for tag in tags
        ]
        matrices[parameter] = np.concatenate(arrays)

    lengths = {key: len(value) for key, value in matrices.items()}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"Calibration arrays have different lengths: {lengths}")
    if lengths["caliba"] < 131_072:
        raise ValueError(
            "Calibration does not cover both active 256x256 Timepix3 chips"
        )
    return (
        matrices["caliba"],
        matrices["calibb"],
        matrices["calibc"],
        matrices["calibt"],
    )


@njit(cache=True)
def map_matrix_idx(matrix_idx):
    """Map the detector's global pixel index into display x/y coordinates.

    The original two-chip orientation is retained. The 256x256 active pixels
    on each chip are displayed as one 512x256 sensor image.

    Returns ``(x, y, chip_id, geometry_valid)``.
    """
    chip_id = matrix_idx // 65_536
    local_idx = matrix_idx % 65_536
    local_x = local_idx // 256
    local_y = local_idx % 256
    if chip_id == 0:
        return float(local_x), float(255 - local_y), chip_id, True
    if chip_id == 1:
        return float(511 - local_x), float(local_y), chip_id, True
    return -1.0, -1.0, chip_id, False


@njit(cache=True)
def calculate_energy_safe(tot, calibration_a, calibration_b, calibration_c, calibration_t):
    """Invert one pixel's ToT calibration curve and select its physical root.

    Multiplying ``ToT = a*E + b - c/(E-t)`` by ``(E-t)`` gives a quadratic
    in energy. This function uses the original discriminant and root-selection
    rules. Unusable calibration or ToT values return ``np.nan``.

    Do not sum the pixels' ToT values and call this function on that sum:
    each individual pixel must be calibrated before any energy summation.
    """
    if calibration_a == 0.0 or tot <= 0.0:
        return np.nan
    coefficient_b = calibration_b - calibration_a * calibration_t - tot
    coefficient_c = tot * calibration_t - calibration_b * calibration_t - calibration_c
    discriminant = (
        coefficient_b * coefficient_b
        - 4.0 * calibration_a * coefficient_c
    )
    if discriminant < 0.0:
        return np.nan

    root = np.sqrt(discriminant)
    energy_1 = (-coefficient_b + root) / (2.0 * calibration_a)
    energy_2 = (-coefficient_b - root) / (2.0 * calibration_a)
    minimum_energy = max(0.0, calibration_t)

    # For standard positive-slope gain (calibration_a > 0), the rising physical
    # branch above the asymptote calibration_t is the upper root energy_1.
    if calibration_a > 0.0:
        if np.isfinite(energy_1) and energy_1 > minimum_energy:
            return energy_1
        if np.isfinite(energy_2) and energy_2 > minimum_energy:
            return energy_2
        return np.nan

    best = np.nan
    if np.isfinite(energy_1) and energy_1 > minimum_energy:
        best = energy_1
    if np.isfinite(energy_2) and energy_2 > minimum_energy:
        if np.isnan(best):
            best = energy_2
    return best


# Independent, read-only observation of the original quadratic.  Keeping this
# separate leaves calculate_energy_safe and its root-selection policy untouched.
@njit(cache=True, inline="always")
def _observe_calibration_roots(tot, a, b, c, t):
    """Return boolean flags for one attempted inversion (not for a photon).

    Zero/negative a and nonfinite coefficients are coefficient flags. Root
    flags are evaluated only for finite coefficients, a != 0, and finite
    nonnegative discriminant. The acceptance test matches the original solver.
    A repeated root can occupy both root slots; distinct ambiguity is separate.
    No diagnostic flag changes the energy returned by the original solver.
    """
    zero_a = a == 0.0
    negative_a = a < 0.0
    nonfinite_coeff = not (np.isfinite(a) and np.isfinite(b)
                           and np.isfinite(c) and np.isfinite(t))
    if zero_a or nonfinite_coeff:
        return (zero_a, negative_a, nonfinite_coeff, False, False,
                False, False, False, False, False, False, False)
    # Match the solver's expression and operation order exactly.
    B = b - a * t - tot
    C = tot * t - b * t - c
    discriminant = B * B - 4.0 * a * C
    if not np.isfinite(discriminant):
        return (zero_a, negative_a, nonfinite_coeff, True, False,
                False, False, False, False, False, False, False)
    if discriminant < 0.0:
        return (zero_a, negative_a, nonfinite_coeff, False, True,
                False, False, False, False, False, False, False)
    root = np.sqrt(discriminant)
    E1 = (-B + root) / (2.0 * a)
    E2 = (-B - root) / (2.0 * a)
    minimum = max(0.0, t)
    finite1, finite2 = np.isfinite(E1), np.isfinite(E2)
    positive1, positive2 = finite1 and E1 > 0.0, finite2 and E2 > 0.0
    admissible1, admissible2 = finite1 and E1 > minimum, finite2 and E2 > minimum
    both_admissible = admissible1 and admissible2
    return (zero_a, negative_a, nonfinite_coeff, False, False, True,
            not (finite1 and finite2), positive1 and positive2,
            both_admissible, both_admissible and E1 != E2,
            not (admissible1 or admissible2), discriminant == 0.0)


ROOT_COUNT_KEYS = (
    "zero_a", "negative_a", "nonfinite_coefficients", "nonfinite_discriminant",
    "negative_discriminant", "root_pairs_evaluated", "nonfinite_roots",
    "both_roots_positive", "both_roots_admissible", "both_distinct_roots_admissible",
    "neither_root_admissible", "zero_discriminant",
)


@njit(cache=True, parallel=True)
def _calibrate_pixels(
    tot_array,
    matrix_idx_array,
    calibration_a,
    calibration_b,
    calibration_c,
    calibration_t,
    fallback_threshold_keV,
    nominal_threshold_keV=0.0,
):
    """Calibrate all recorded pixel hits independently, in parallel.

    Inputs
    ------
    tot_array, matrix_idx_array:
        Chronologically sorted raw ToT and pixel-index arrays. Their ordering
        must already agree; this routine does not reorder hits.
    calibration_a/b/c/t:
        The four arrays obtained from ``load_calibration_matrices``.
    fallback_threshold_keV:
        When positive, failed inversions for hits with ``ToT <= 15`` and a
        nonzero ``a`` coefficient are assigned this energy. A value of 0
        disables the fallback. The fallback is the original approximation,
        not an independent energy measurement.

    Outputs
    -------
    (x, y, pixel_energy, chip_id, valid_geometry, valid_energy, audit_counts)

    nominal_threshold_keV is independent of fallback; a nonpositive value
    disables below-threshold comparison. Audit counts are scalar parallel
    reductions: skipped geometry, skipped ToT, attempted, successful,
    failed, fallback assignments, successful below-threshold hits, and
    independent quadratic-root diagnostics (ROOT_COUNT_KEYS).

    All returned arrays have one element per input hit. ``valid_geometry``
    indicates an accepted pixel with positive ToT; ``valid_energy`` indicates
    a calibrated or threshold-assigned energy. ``np.nan`` denotes invalid
    energy. Charge-sharing reconstruction uses these arrays unchanged.

    The original calibration and fallback branches are preserved. Diagnostic
    counters are parallel scalar reductions, not shared mutable arrays.
    """
    event_count = len(tot_array)
    x_all = np.empty(event_count, dtype=np.float64)
    y_all = np.empty(event_count, dtype=np.float64)
    energy_all = np.empty(event_count, dtype=np.float64)
    chip_all = np.empty(event_count, dtype=np.int32)
    valid_geometry = np.zeros(event_count, dtype=np.bool_)
    valid_energy = np.zeros(event_count, dtype=np.bool_)

    skipped_geometry = skipped_tot = attempted = successful = failed = fallback = below = 0
    zero_a = negative_a = nonfinite_coeff = nonfinite_disc = negative_disc = 0
    root_pairs = nonfinite_roots = both_positive = both_admissible = 0
    both_distinct = neither_admissible = zero_disc = 0
    for event_index in prange(event_count):
        matrix_idx = matrix_idx_array[event_index]
        tot = tot_array[event_index]
        x, y, chip_id, geometry_ok = map_matrix_idx(matrix_idx)
        x_all[event_index] = x
        y_all[event_index] = y
        chip_all[event_index] = chip_id
        energy_all[event_index] = np.nan
        if not geometry_ok:
            skipped_geometry += 1
            continue
        if tot <= 0.0:
            skipped_tot += 1
            continue
        attempted += 1
        valid_geometry[event_index] = True
        energy = calculate_energy_safe(
            tot,
            calibration_a[matrix_idx],
            calibration_b[matrix_idx],
            calibration_c[matrix_idx],
            calibration_t[matrix_idx],
        )
        # Read-only audit, independent of the fallback and original root choice.
        flags = _observe_calibration_roots(
            tot, calibration_a[matrix_idx], calibration_b[matrix_idx],
            calibration_c[matrix_idx], calibration_t[matrix_idx])
        zero_a += int(flags[0])
        negative_a += int(flags[1])
        nonfinite_coeff += int(flags[2])
        nonfinite_disc += int(flags[3])
        negative_disc += int(flags[4])
        root_pairs += int(flags[5])
        nonfinite_roots += int(flags[6])
        both_positive += int(flags[7])
        both_admissible += int(flags[8])
        both_distinct += int(flags[9])
        neither_admissible += int(flags[10])
        zero_disc += int(flags[11])
        if not np.isnan(energy):
            successful += 1
            if nominal_threshold_keV > 0.0 and energy < nominal_threshold_keV:
                below += 1
            energy_all[event_index] = energy
            valid_energy[event_index] = True
        else:
            failed += 1
            if (
                fallback_threshold_keV > 0.0
                and calibration_a[matrix_idx] != 0.0
                and tot <= 15.0
            ):
                # Original fallback condition, counted only when actually executed.
                fallback += 1
                energy_all[event_index] = fallback_threshold_keV
                valid_energy[event_index] = True
    audit_counts = (skipped_geometry, skipped_tot, attempted, successful, failed, fallback, below,
                    zero_a, negative_a, nonfinite_coeff, nonfinite_disc, negative_disc,
                    root_pairs, nonfinite_roots, both_positive, both_admissible, both_distinct,
                    neither_admissible, zero_disc)
    return x_all, y_all, energy_all, chip_all, valid_geometry, valid_energy, audit_counts


CALIBRATION_COUNT_KEYS = (
    "input_records", "skipped_geometry", "skipped_nonpositive_tot",
    "attempted", "successful", "failed", "fallback_assigned",
    "unresolved", "successful_below_threshold", "successful_threshold_compared",
) + ROOT_COUNT_KEYS

def calibration_audit(counts, nominal_threshold_keV, fallback_threshold_keV):
    """Summarize actual branches, not inferred equality to a threshold."""
    geometry, tot, attempted, successful, failed, fallback, below = map(int, counts[:7])
    roots = dict(zip(ROOT_COUNT_KEYS, map(int, counts[7:]), strict=True))
    comparable = bool(np.isfinite(nominal_threshold_keV) and nominal_threshold_keV > 0)
    return dict(
        input_records=geometry + tot + attempted, skipped_geometry=geometry,
        skipped_nonpositive_tot=tot, attempted=attempted, successful=successful,
        failed=failed, fallback_assigned=fallback, unresolved=failed - fallback,
        successful_below_threshold=below,
        successful_threshold_compared=successful if comparable else 0,
        nominal_threshold_keV=float(nominal_threshold_keV) if comparable else None,
        fallback_threshold_keV=float(fallback_threshold_keV),
        **roots,
    )

def summarize_calibration_audits(acquisitions):
    """Aggregate processed acquisitions; each uses its own nominal threshold."""
    rows = [a["calibration_audit"] for a in acquisitions if "calibration_audit" in a]
    if not rows:
        return None
    return {**{key: sum(row[key] for row in rows) for key in CALIBRATION_COUNT_KEYS},
            "scope": "All hits passed to calibration, after reader clipping; before clustering and plot/export filters",
            "acquisitions_with_audit": len(rows),
            "root_diagnostics_scope": "Attempted pixel hits; roots evaluated for finite coefficients, nonzero a and finite nonnegative discriminant; admissible = finite E > max(0,t); flags overlap, not a partition"}
