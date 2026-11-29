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

    ToT(E) = a*E + b + c/(E - t)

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

    Multiplying ``ToT = a*E + b + c/(E-t)`` by ``(E-t)`` gives a quadratic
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


@njit(cache=True, parallel=True)
def _calibrate_pixels(
    tot_array,
    matrix_idx_array,
    calibration_a,
    calibration_b,
    calibration_c,
    calibration_t,
    fallback_threshold_keV,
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
    (x, y, pixel_energy, chip_id, valid_geometry, valid_energy)

    All returned arrays have one element per input hit. ``valid_geometry``
    indicates an accepted pixel with positive ToT; ``valid_energy`` indicates
    a calibrated or threshold-assigned energy. ``np.nan`` denotes invalid
    energy. Charge-sharing reconstruction uses these arrays unchanged.

    The implementation below is copied from the original parallel kernel.
    """
    event_count = len(tot_array)
    x_all = np.empty(event_count, dtype=np.float64)
    y_all = np.empty(event_count, dtype=np.float64)
    energy_all = np.empty(event_count, dtype=np.float64)
    chip_all = np.empty(event_count, dtype=np.int32)
    valid_geometry = np.zeros(event_count, dtype=np.bool_)
    valid_energy = np.zeros(event_count, dtype=np.bool_)

    for event_index in prange(event_count):
        matrix_idx = matrix_idx_array[event_index]
        tot = tot_array[event_index]
        x, y, chip_id, geometry_ok = map_matrix_idx(matrix_idx)
        x_all[event_index] = x
        y_all[event_index] = y
        chip_all[event_index] = chip_id
        energy_all[event_index] = np.nan
        if not geometry_ok or tot <= 0.0:
            continue
        valid_geometry[event_index] = True
        energy = calculate_energy_safe(
            tot,
            calibration_a[matrix_idx],
            calibration_b[matrix_idx],
            calibration_c[matrix_idx],
            calibration_t[matrix_idx],
        )
        if not np.isnan(energy):
            energy_all[event_index] = energy
            valid_energy[event_index] = True
        elif (
            fallback_threshold_keV > 0.0
            and calibration_a[matrix_idx] != 0.0
            and tot <= 15.0
        ):
            # Low-ToT skirt pixel near comparator turn-on where hyperbola inversion
            # has negative discriminant: assign hardware comparator threshold energy.
            energy_all[event_index] = fallback_threshold_keV
            valid_energy[event_index] = True
    return x_all, y_all, energy_all, chip_all, valid_geometry, valid_energy
