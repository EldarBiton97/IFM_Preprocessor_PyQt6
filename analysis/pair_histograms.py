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
def _cross_windows(local_ns, reference_mask, start, window, gate_ns, flags, companions):
    """Count both companion definitions in linear time, even for long windows.

    The active tail supplies history, but only new later endpoints contribute.
    At a comparison, credit previously unaccompanied references back to the
    last comparison at most once. Keep flags for the next input block.
    """
    n = len(local_ns)
    previous = np.empty((2,n),np.int64)
    last_ref = last_comp = -1
    for j in range(n):
        previous[0,j], previous[1,j] = last_ref, last_comp
        if reference_mask[j]:
            last_ref = j
        else:
            last_comp = j
    fixed = np.floor((local_ns - gate_ns)/window)
    for mode in range(2):
        bit = 1 << mode
        first = credited = refs = 0
        for j in range(n):
            while ((local_ns[j]-local_ns[first] > window/2) if mode == 0
                   else (fixed[j] != fixed[first])):
                refs -= int(reference_mask[first])
                first += 1
            if j >= start:
                if reference_mask[j]:
                    other = j-first-refs
                    companions[mode,0] += other
                    if other:
                        flags[j] |= bit
                        companions[mode,1] += 1
                else:
                    companions[mode,0] += refs
                    for i in range(max(first,credited), j):
                        if reference_mask[i] and not flags[i] & bit:
                            flags[i] |= bit
                            companions[mode,1] += 1
                    credited = j+1
            refs += int(reference_mask[j])
    return previous


@njit(cache=True, nogil=True)
def _scan(times, pixels, start, edges, ports, masks, raw, either, hist, ties,
          reference, previous):
    """Count pairs by later endpoint. Return at bounded work intervals.

    masks[p] packs up to 32 region memberships. A union occupies ONE bit.
    Photon inputs already satisfy the selected region and energy condition.
    """
    maximum = max(edges[-1], -edges[0])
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
        if reference:
            # Same bounded backward scan, jumping directly to the opposite
            # stream so a bright reference port never scans its own pairs.
            later_is_ref = int(ports[q] == reference)
            i = previous[later_is_ref,j]
            while i >= 0:
                delta = times[j]-times[i]
                if delta > stop_s:
                    break
                budget -= 1
                dt = np.floor(delta*1e9/TICK_NS + .5)*TICK_NS
                signed = -dt if later_is_ref else dt
                if edges[0] <= signed < edges[-1]:
                    hist[0, np.searchsorted(edges,signed,side="right")-1] += 1
                    ties[0] += int(dt == 0)
                i = previous[later_is_ref,i]
            if budget <= 0:
                return j+1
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

    def __init__(self, edges, ports, masks, raw, either, hist, ties,
                 *, reference=0, window=0., origin=0., gate_start=0.):
        self.ports = ports
        self.reference, self.window = reference, window
        self.origin, self.gate_start = origin, gate_start
        self.flags = np.empty(0, np.uint8)
        self.companions = np.zeros((2, 2), np.int64)
        self.args = (edges, ports, masks, raw, either, hist, ties)
        self.horizon_s = (max(edges[-1], -edges[0], window) + TICK_NS) * 1e-9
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
        previous = np.empty((2,0), np.int64)
        if self.reference:
            flags = np.pad(self.flags, (0, len(times)-start))
            # Native clock coordinates avoid drift at integer window edges.
            local_ns = np.rint((times-self.origin)*1e9/TICK_NS)*TICK_NS
            gate_ns = (self.gate_start-self.origin)*1e9
            # Snap floating subtraction noise only at a native clock boundary.
            tick = round(gate_ns / TICK_NS) * TICK_NS
            if abs(tick - gate_ns) <= 2*np.spacing(self.gate_start)*1e9:
                gate_ns = tick
            previous = _cross_windows(local_ns, self.ports[pixels]==self.reference,
                                      start, self.window, gate_ns, flags, self.companions)
        while start < len(times):
            check()
            start = _scan(times, pixels, start, *self.args, self.reference, previous)
        first = np.searchsorted(times, times[-1] - self.horizon_s)
        if self.reference:
            self.flags = flags[first:].copy()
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


def signed_reference(edges_ns, widths_s, counts):
    """Integrate ordered slot products at signed lags without enumerating slots.

    Equal tick-aligned blocks at least as long as the lag horizon, except
    possibly the final block. A nonzero lag can cross at most one boundary.
    """
    h = TICK_NS * 1e-9
    rates = np.asarray(counts, float) / np.asarray(widths_s)[:, None]
    full, tail = widths_s[0], widths_s[-1]
    within = np.dot(rates[:-1, 0], rates[:-1, 1])
    last = rates[-1, 0] * rates[-1, 1]
    # k > 0: sum h * (T - k*h) over matching ticks, clipped at T.
    ticks = np.ceil(edges_ns / TICK_NS).astype(np.int64)
    ticks += ticks * TICK_NS < edges_ns
    ticks -= (ticks - 1) * TICK_NS >= edges_ns
    result = np.zeros(len(edges_ns)-1)
    def interior(duration, lo, upper):
        hi = np.minimum(upper, int(np.floor(duration/h)) + 1)
        return np.maximum(hi-lo, 0) * h * np.maximum(0., duration - (lo+hi-1)*h/2)

    for a, b, ref, comp in ((ticks[:-1], ticks[1:], 0, 1),
                             (1-ticks[1:], 1-ticks[:-1], 1, 0)):
        lo = np.maximum(a, 1)
        result += within * interior(full, lo, b) + last * interior(tail, lo, b)
        if len(rates) > 1:
            # Across a boundary k slots are available, capped by the later block.
            cross = np.dot(rates[:-2, ref], rates[1:-1, comp])
            n = np.maximum(b-lo, 0)
            result += cross * n * (lo+b-1) * h*h/2
            split = np.clip(int(np.floor(tail/h)) + 1, lo, np.maximum(lo, b))
            area = (split-lo)*(lo+split-1)*h*h/2 + np.maximum(b-split, 0)*h*tail
            result += rates[-2, ref]*rates[-1, comp] * area
    # One reference and one comparison. No half weight for a tie.
    n = int(np.floor(tail/h))
    result[(ticks[:-1] <= 0) & (ticks[1:] > 0)] += (
        within*full*h + last*(n*h*h + (tail-n*h)**2))
    return result
