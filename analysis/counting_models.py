"""Statistical diagnostics on recorded populations and a separate incident model."""

import math

import numpy as np

from analysis.timing_diagnostics import APP_VERSION


def segment_edges(lo, hi, width_s, limit=20000):
    """File-local integration including a final partial bin. Zero means one bin."""
    if not np.isfinite([lo, hi, width_s]).all() or hi <= lo or width_s < 0:
        raise ValueError("Require positive finite exposure and nonnegative segment width.")
    if not width_s or width_s >= hi - lo:
        return np.array([lo, hi])
    n = (hi - lo) / width_s
    if n > limit + 1e-9:
        raise ValueError(f"Use longer segments (limit {limit:,} per acquisition).")
    edges = lo + np.arange(math.ceil(n)) * width_s
    return np.append(edges[edges < hi - 4 * np.spacing(hi)], hi)


def output_ratio(counts):
    """Input order P2, P5, P3, P6. Defined zeros and undefined ratios differ."""
    a, b, c, d = map(int, counts)
    ratio = a * d / (b * c) if b and c and d else None
    sigma = ratio * math.sqrt(sum(1 / n for n in (a, b, c, d))) if ratio else None
    return dict(P2=a, P5=b, P3=c, P6=d, D=ratio, counting_sigma=sigma)


def poisson_additional(rate_hz, duration_ns):
    return -np.expm1(-np.asarray(rate_hz) * np.asarray(duration_ns) * 1e-9)


def blocked_arm(flux_hz, duration_ns, lower=None, upper=None, targets=(99.0, 99.9, 99.99)):
    """Additional arrivals independent of the conditioning dark-port event."""
    inputs = {"assumed": flux_hz, "lower": lower, "upper": upper}
    rates = {k: v for k, v in inputs.items() if v is not None}
    if (
        flux_hz is None
        or not np.isfinite([duration_ns, *rates.values(), *targets]).all()
        or not 1e-9 <= duration_ns <= 1e18
        or min(rates.values()) < 0
        or max(rates.values()) > 1e100
        or (lower is not None and lower > flux_hz)
        or (upper is not None and upper < flux_hz)
        or not len(targets)
        or any(not 0 < q <= 100 for q in targets)
    ):
        raise ValueError(
            "Enter nonnegative ordered fluxes, a positive duration in ns and targets in (0, 100]."
        )

    def prediction(f, t):
        return dict(
            flux_hz=f,
            duration_ns=t,
            p_none=np.exp(-np.asarray(f) * t * 1e-9),
            p_additional=poisson_additional(f, t),
        )

    return dict(
        schema="ifm.blocked_arm",
        schema_version=1,
        software_version=APP_VERSION,
        model="Prediction only. Independent homogeneous Poisson arrivals at the blocked arm "
        "conditional on dark-port detection. No absorption or detector correction.",
        points={k: prediction(v, duration_ns) for k, v in rates.items()},
        limits=[
            dict(required_none_percent=q, maximum_hz=-math.log(q / 100) / (duration_ns * 1e-9))
            for q in targets
        ],
        by_duration=prediction(flux_hz, np.linspace(0, 2 * duration_ns, 201)),
        by_flux=prediction(np.linspace(0, 2 * max(rates.values()), 201), duration_ns),
    )
