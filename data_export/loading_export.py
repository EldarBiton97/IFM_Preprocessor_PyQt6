"""Tabular views of the numerical aggregates stored in dead-time reports."""


def _rows(items, keys):
    yield keys
    for item in items:
        yield [item[k] for k in keys]


def _rate_rows(group, key):
    yield "raw_left_hz", "raw_right_hz", "segments", "group_index", "count", "fraction"
    if group:
        for a, b, n, row in zip(
            group["rate_edges_hz"], group["rate_edges_hz"][1:], group["segments"], group[key]
        ):
            total = row.sum()
            for k, v in enumerate(row):
                yield a, b, n, k, v, v / total if total else None


def spot_rows(region, k):
    if k <= 2:
        yield from _rows(region["pixels"], [key for key in region["pixels"][0] if key != "audit"])
    elif k >= 8:
        key = (
            "tot_groups_of_16_ticks",
            "cluster_size_1_to_10plus",
            "valid_energy_underflow_1keV_overflow",
        )[k - 8]
        yield from _rate_rows(region["rate_spectra"], key)
    else:
        keys = (
            "acquisition_index",
            "start_s",
            "end_s",
            "raw_hits",
            "raw_hz",
            "photons",
            "photon_hz",
            "hottest_hz",
            "global_hz",
            "uncertain",
        )
        yield (
            *keys,
            "peak_x",
            "peak_y",
            "centroid_x",
            "centroid_y",
            "pixel_x",
            "pixel_y",
            "hits",
            "events",
            "fraction",
        )
        for q in region["segments"]:
            base = [q[key] for key in keys]
            for key in ("hottest_xy", "centroid_xy"):
                base.extend(q[key] if q[key] is not None else (None, None))
            for j, p in enumerate(region["pixels"]):
                yield (
                    *base,
                    p["x"],
                    p["y"],
                    q["pixel_hits"][j],
                    q["pixel_photons"][j],
                    q["fractions"][j] if q["fractions"] is not None else None,
                )


def pixel_rows(r, k):
    if k in (0, 6, 7):
        yield from _rows(
            r["segments"],
            (
                "acquisition_index",
                "start_s",
                "end_s",
                "hits",
                "rate_hz",
                "busy_fraction",
                "gaps",
                "mean_ns",
                "p1",
                "p5",
                "p50",
                "p95",
                "p99",
            ),
        )
    elif k in (1, 4):
        name = "gap" if k == 1 else "wait"
        edges = r[name + "_edges_ns"]
        models = r["exponential_counts"] if k == 4 else {}
        yield "left_ns", "right_ns", "count", *models
        yield from zip(edges, edges[1:], r[name + "_counts"], *models.values())
    elif k in (2, 3):
        yield "tot_ns", "recovery_ns", "hits"
        yield from zip(r["tot_ns"], r["recovery_ns"], r["pulse_counts"])
    elif k == 5:
        yield "recovery_left_ns", "recovery_right_ns", "gap_left_ns", "gap_right_ns", "count"
        x, y = r["recovery_edges_ns"], r["density_gap_edges_ns"]
        for i, row in enumerate(r["density"]):
            for j, v in enumerate(row):
                yield x[i], x[i + 1], y[j], y[j + 1], v
    elif k == 8:
        yield from _rate_rows(r["tot_vs_rate"], "counts")
    else:
        yield "rate_source", "p_additional"
        yield from r["probabilities"].items()
