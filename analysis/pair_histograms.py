"""Bounded-window pair counters and the quantized independent-arrival model.

The input to each scan is ONE chronological acquisition. Pixel numbers here
are row-major assembled coordinates, not calibration matrix indices.
"""
from __future__ import annotations

import numpy as np
from numba import njit

from analysis.histograms import SENSOR_HEIGHT as HEIGHT, SENSOR_WIDTH as WIDTH
from analysis.pnr_diagnostics import neighbor_rates
from analysis.timing_diagnostics import NEIGHBOR_DT_FINE_STEP_NS as TICK_NS, NEIGHBOR_DT_MAX_NS
from core.calibration import map_matrix_idx

CATEGORIES = (
    "A · Same pixel",
    "B · Adjacent, same chip",
    "C · Nonadjacent, same port",
    "D · Different ports, same chip",
    "E · Different chips",
    "F · Port 2 ↔ Port 5",
    "G · All pairs",
)
A, B, C, D, E, F, G = range(len(CATEGORIES))


@njit(cache=True, nogil=True)
def raw_pixel_lookup():
    """Reuse the production coordinate transform once per detector pixel."""
    lookup = np.empty(WIDTH * HEIGHT, np.int32)
    for i in range(len(lookup)):
        x, y, _, valid = map_matrix_idx(i)
        if not valid:
            raise ValueError("Invalid raw geometry")
        lookup[i] = int(y) * WIDTH + int(x)
    return lookup


@njit(cache=True, nogil=True)
def _scan(times, pixels, start, edges, ports, masks, raw, either, hist, ties):
    """Count pairs by later endpoint. Return at bounded work intervals.

    masks[p] packs up to 32 region memberships. A union occupies ONE bit.
    Photon inputs already satisfy the selected region and energy condition.
    """
    maximum = edges[-1]
    step = edges[1]
    # Match the original floating cutoff exactly for the standard raw view.
    legacy = raw and maximum == NEIGHBOR_DT_MAX_NS
    stop_s = (maximum if legacy else maximum + TICK_NS) * 1e-9
    budget = 2_000_000
    for j in range(start, len(times)):
        q = pixels[j]
        x, y = q % WIDTH, q // WIDTH
        if raw and not either and not masks[q]:
            continue
        for i in range(j - 1, -1, -1):
            delta = times[j] - times[i]
            if delta > stop_s:
                break
            budget -= 1
            p = pixels[i]
            same_chip = (p % WIDTH) // 256 == x // 256
            adjacent = (same_chip and p != q and abs(p % WIDTH - x) <= 1
                        and abs(p // WIDTH - y) <= 1)
            if raw:
                if not adjacent:
                    continue
                bits = (masks[p] | masks[q]) if either else (masks[p] & masks[q])
                if not bits:
                    continue
            # Clock output lives on the native grid. Remove floating-point
            # subtraction noise, including after addition of a file offset.
            dt = np.floor(delta * 1e9 / TICK_NS + 0.5) * TICK_NS
            if dt > maximum or (not raw and dt == maximum):
                break
            k = min(int(dt / step), len(edges) - 2)
            # Correct division rounding at non-binary display bin widths.
            if dt < edges[k]:
                k -= 1
            elif k + 2 < len(edges) and dt >= edges[k + 1]:
                k += 1
            if raw:
                r = 0
                while bits:
                    if bits & 1:
                        hist[r, k] += 1
                        ties[r] += int(dt == 0)
                    bits >>= 1
                    r += 1
            else:
                a, b = ports[p], ports[q]
                hist[G, k] += 1
                ties[G] += int(dt == 0)
                if p == q:
                    hist[A, k] += 1
                    ties[A] += int(dt == 0)
                elif adjacent:
                    hist[B, k] += 1
                    ties[B] += int(dt == 0)
                elif a and a == b:
                    hist[C, k] += 1
                    ties[C] += int(dt == 0)
                if not same_chip:
                    hist[E, k] += 1
                    ties[E] += int(dt == 0)
                elif a and b and a != b:
                    hist[D, k] += 1
                    ties[D] += int(dt == 0)
                if (a == 2 and b == 5) or (a == 5 and b == 2):
                    hist[F, k] += 1
                    ties[F] += int(dt == 0)
        if budget <= 0:
            return j + 1
    return len(times)


class PairCounter:
    """Keep only the active tail across input chunks, never a list of pairs."""

    def __init__(self, edges, ports, masks, raw, either, hist, ties):
        self.args = (edges, ports, masks, raw, either, hist, ties)
        self.horizon_s = (edges[-1] + TICK_NS) * 1e-9
        self.times = np.empty(0)
        self.pixels = np.empty(0, np.int32)

    def feed(self, times, pixels, check):
        if not len(times):
            return
        if (not np.isfinite(times).all() or np.any(times[1:] < times[:-1])
                or (len(self.times) and times[0] < self.times[-1])):
            raise ValueError("Pair analysis requires finite, sorted times.")
        start = len(self.times)
        if start:
            times = np.concatenate((self.times, times))
            pixels = np.concatenate((self.pixels, pixels))
        while start < len(times):
            check()
            start = _scan(times, pixels, start, *self.args)
        first = np.searchsorted(times, times[-1] - self.horizon_s)
        self.times = times[first:].copy()
        self.pixels = pixels[first:].copy()


def rate_products(counts, ports, exposure_s):
    """Sum ordered pixel-rate products for each symmetric category.

    Do subtractions in count space to avoid cancellation for empty classes.
    No dense matrix of pixel pairs is needed.
    """
    n = counts.reshape(HEIGHT, WIDTH).astype(float)
    port = ports.reshape(n.shape)
    result = np.zeros(len(CATEGORIES))
    result[A] = (n * n).sum()
    result[B] = (n * neighbor_rates(n)).sum()
    left = n[:, :256].sum()
    right = n[:, 256:].sum()
    result[E] = 2 * left * right
    result[G] = (left + right) ** 2
    per_chip = np.zeros((7, 2))
    for p in range(1, 7):
        inside = np.where(port == p, n, 0.)
        total = inside.sum()
        if total:
            per_chip[p] = inside[:, :256].sum(), inside[:, 256:].sum()
            result[C] += (inside * (total - inside - neighbor_rates(inside))).sum()
    result[D] = (per_chip * (per_chip.sum(axis=0) - per_chip)).sum()
    result[F] = 2 * per_chip[2].sum() * per_chip[5].sum()
    return result / exposure_s**2


def tick_exposure(edges_ns, exposure_s):
    """Exact seconds² per bin for a gate starting on a model tick boundary.

    T = n full ticks of width h plus a final fraction f. For k >= 1,
    sum slot-width products (n-k)h² + hf, through lag n inclusive.
    For ties use half the sum of squared widths (unordered pairs).
    """
    if not np.isfinite(exposure_s) or exposure_s <= 0:
        raise ValueError("A positive exposure is required.")
    h = TICK_NS * 1e-9
    n = int(np.floor(exposure_s / h))
    f = max(0., exposure_s - n * h)
    ticks = np.ceil(edges_ns / TICK_NS).astype(np.int64)
    # Compare with the very same edges as the measured kernel.
    ticks += ticks * TICK_NS < edges_ns
    ticks -= (ticks - 1) * TICK_NS >= edges_ns
    lo = np.maximum(ticks[:-1], 1)
    hi = np.minimum(ticks[1:], n + 1)
    count = np.maximum(hi - lo, 0)
    values = count * h * ((n - (lo + hi - 1) / 2) * h + f)
    values[0] += (n * h**2 + f**2) / 2
    return values
