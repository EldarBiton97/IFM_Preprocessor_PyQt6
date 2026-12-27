"""Signed two-port mode for the existing photon pair scan."""

from dataclasses import dataclass

import numpy as np

from analysis.counting_models import output_ratio, segment_edges
from analysis.pair_histograms import TICK_NS, signed_reference

OUTPUTS = (2, 5, 3, 6)


@dataclass(frozen=True)
class CrossPorts:
    reference: int = 2
    comparison: int = 5
    negative_ns: float = 1000.0
    window_ns: float = 20.0
    integration_s: float = 10.0
    rate_block_s: float = 0.0

    def edges(self, cfg):
        if (
            cfg.population == "raw"
            or self.reference == self.comparison
            or any(p not in range(1, 7) for p in (self.reference, self.comparison))
        ):
            raise ValueError("Choose two distinct photon ports.")
        if (
            not np.isfinite([self.negative_ns, self.window_ns, self.integration_s, self.rate_block_s]).all()
            or not 0 <= self.negative_ns <= 1e6
            or not 0.001 <= self.window_ns <= 1e6
            or self.integration_s <= 0
            or self.rate_block_s < 0
        ):
            raise ValueError(
                "Use 0–1 ms negative extent, 0.001–1,000,000 ns full window, "
                "positive D integration and nonnegative rate block."
            )
        if self.rate_block_s:
            ticks = self.rate_block_s * 1e9 / TICK_NS
            if abs(ticks - round(ticks)) > 1e-5 or round(ticks) * TICK_NS < max(
                self.negative_ns, cfg.maximum_ns
            ):
                raise ValueError("Rate blocks must span the delay horizon and contain whole ToA ticks.")
        if np.ceil(self.negative_ns / cfg.bin_ns) + np.ceil(cfg.maximum_ns / cfg.bin_ns) > 20000:
            raise ValueError("Use at most 20,000 signed delay bins.")
        positive = cfg.edges()
        if not self.negative_ns:
            return positive
        negative = -np.arange(1, np.ceil(self.negative_ns / cfg.bin_ns)) * cfg.bin_ns
        return np.r_[-self.negative_ns, negative[::-1], positive]


def companion_summary(matrix, n):
    return {
        mode: dict(
            pairs=int(pairs),
            references=int(n),
            with_companion=int(unique),
            probability=int(unique) / int(n) if n else None,
        )
        for mode, (pairs, unique) in zip(("centered", "fixed"), matrix)
    }


class PortBins:
    """Integrate D and the optional slower reference during photon selection."""

    def __init__(self, cross, audit, start_s):
        self.cross = cross
        self.outside_outputs = False
        self.origin = max(audit["offset_s"] or 0.0, start_s)
        exposure = audit["selected_exposure_s"]
        self.rate_edges = self.d_edges = None
        if exposure:
            self.rate_edges = segment_edges(0.0, exposure, cross.rate_block_s)
            self.d_edges = segment_edges(0.0, exposure, cross.integration_s)
        self.rates = np.zeros((len(self.rate_edges) - 1 if exposure else 1, 2), np.int64)
        self.outputs = np.zeros((len(self.d_edges) - 1 if exposure else 1, 4), np.int64)

    def feed(self, times, ports):
        if (
            self.d_edges is not None
            and len(times)
            and (times[0] < self.origin or times[-1] > self.origin + self.d_edges[-1])
        ):
            outside = (times < self.origin) | (times > self.origin + self.d_edges[-1])
            self.outside_outputs |= bool(np.isin(ports[outside], OUTPUTS).any())
        for edges, counts, labels in (
            (self.d_edges, self.outputs, OUTPUTS),
            (self.rate_edges, self.rates, (self.cross.reference, self.cross.comparison)),
        ):
            if edges is None:
                counts[0] += [np.count_nonzero(ports == p) for p in labels]
            else:
                bins = np.searchsorted(self.origin + edges[1:-1], times, side="right")
                for j, p in enumerate(labels):
                    counts[:, j] += np.bincount(bins[ports == p], minlength=len(counts))

    def finish(self, audit, edges, counter, have_outputs):
        counts = self.rates.sum(axis=0)
        audit["companions"] = companion_summary(counter.companions, counts[0])
        if have_outputs:
            audit["output_ratio"] = output_ratio(self.outputs.sum(axis=0))
        if have_outputs and self.outside_outputs:
            audit["output_bins_warning"] = (
                "Output events outside configured exposure. D time bins unavailable."
            )
        if have_outputs and self.d_edges is not None and not self.outside_outputs:
            audit["output_bins"] = [
                dict(start_s=self.origin + a, end_s=self.origin + b, **output_ratio(n))
                for a, b, n in zip(self.d_edges, self.d_edges[1:], self.outputs)
            ]
        if self.rate_edges is None or audit["rate_unavailable_reason"]:
            return 0.0
        widths = np.diff(self.rate_edges)
        audit["reference_blocks"] = dict(
            start_s=self.origin,
            widths_s=widths,
            reference_counts=self.rates[:, 0],
            comparison_counts=self.rates[:, 1],
        )
        return signed_reference(edges, widths, self.rates)


def describe_cross(report, cross, have_outputs):
    ref, comp = cross.reference, cross.comparison
    files = report["acquisitions"]
    totals = np.zeros((2, 2), np.int64)
    for a in files:
        totals += [[q["pairs"], q["with_companion"]] for q in a["companions"].values()]
    n = sum(a["selected_by_port"][str(ref)]["count"] for a in files)
    report.update(
        companions=companion_summary(totals, n),
        classification=f"Exclusive P{ref} reference, P{comp} comparison. τ = t{comp} − t{ref}.",
        pairing="One pair per reference/comparison combination within each acquisition. "
        "Nearest tick, signed [left,right) bins. Both times in inclusive preview. "
        "Companions use the full selected streams independent of histogram range.",
        coincidence="Centered |τ| ≤ full window/2. Fixed bins of full window duration from "
        "selected gate start, left closed, include partial final bin. Both clipped "
        "to recorded selection. Probability = unique accompanied references / all references.",
        output_ratio=output_ratio([sum(a["output_ratio"][f"P{p}"] for a in files) for p in OUTPUTS])
        if have_outputs
        else None,
        output_definition="D = (N2/N5)/(N3/N6). Independent Poisson delta-method sigma "
        "D sqrt(sum 1/N), approximate for large counts. Bins restart per "
        "acquisition, final partial included. Interference affects object out. "
        "Unity does not establish linearity."
        if have_outputs
        else "D unavailable without defined P2, P5, P3 and P6.",
    )
    report["poisson"]["model"] = (
        "g² = observed_over_expected. Sum ordered reference × comparison rate products "
        "times signed tick-slot overlap, full weight for ties, partial last slot. "
        "Rates fitted per acquisition or per block, including products across adjacent "
        "blocks. Model tick grid anchored at gate start. No loss or absorption correction."
    )
