"""Acquisition-local loading, model coverage and read-only integration."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from test_integration import compare_hdf5
from test_window_sensitivity import COLUMNS, synthetic_files

from analysis.dead_time_diagnostics import DeadTimeConfig, dead_time_report, save_report
from analysis.pair_timing import CrossPorts, PairConfig, pair_report
from analysis.pixel_recovery import pixel_report
from analysis.port_diagnostics import PortROIs
from analysis.spot_stability import (
    SpotConfig,
    compare_spots,
    comparison_input,
    load_comparison,
    stability,
)
from core.reconstruction import process_dataset
from core.t3p_reader import T3P_RECORD_DTYPE, load_advacam_t3p
from data_export.diagnostics_export import build_report
from data_export.hdf5_export import export_processed_hdf5
from data_export.loading_export import pixel_rows, spot_rows


def layout():
    boxes = (
        (10, 14, 10, 14),
        (20, 24, 20, 24),
        (30, 34, 30, 34),
        (40, 44, 40, 44),
        (300, 304, 10, 14),
        (400, 404, 50, 54),
    )
    return PortROIs("synthetic", "synthetic", True, boxes, boxes)


class LoadingTests(unittest.TestCase):
    cfg = DeadTimeConfig(0.0, 1e-5)
    spots = SpotConfig(13.0, 32.0, segment_s=2e-6, margin=1)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.xml, self.paths = synthetic_files(self.root)

    def data(self):
        return process_dataset(
            str(self.root), str(self.xml), 185.0, 250.0, cpu_workers=1, selected_files=self.paths
        )

    def test_stability_centroid_empty_ties_and_partial(self):
        xy = np.array([[10, 20], [11, 20], [12, 20]])
        counts = np.array([[4, 0, 4], [0, 0, 0], [0, 40, 10]])
        i, weak, freq, rows = stability(counts, counts // 2, xy, [(0, 0, 1), (0, 1, 2), (0, 2, 2.5)])
        self.assertEqual(i, 1)
        self.assertFalse(weak)
        np.testing.assert_array_equal(freq, [1, 1, 0])
        self.assertIsNone(rows[1]["hottest_index"])
        self.assertTrue(rows[0]["uncertain"])
        self.assertEqual(rows[0]["global_hz"], 0)
        self.assertEqual(rows[2]["hottest_hz"], 80)
        np.testing.assert_allclose(rows[2]["centroid_xy"], [11.2, 20])
        np.testing.assert_allclose(rows[2]["fractions"], [0, 0.8, 0.2])

    def test_spots_and_comparison_different_peaks(self):
        def read():
            return dead_time_report(self.data(), self.cfg, layout(), spots=self.spots)

        first = read()
        a = first["spots"]["regions"]["P1"]
        self.assertEqual(a["hits"], 6)
        self.assertEqual(a["photons"], 4)
        self.assertEqual(first["spots"]["regions"]["P1 +1"]["hits"], 8)
        self.assertEqual(a["pixels"][0]["chip_local_index"], 2805)
        self.assertAlmostEqual(a["pixels"][0]["fraction"], 2 / 3)
        self.assertEqual(a["median_hz"], 0)
        self.assertEqual(len(a["segments"]), 6)
        for name, h in a["rate_spectra"].items():
            if name not in ("segments", "rate_edges_hz"):
                self.assertEqual(h.sum(), 6 if name.startswith("tot") else 4)
        for path in self.paths:
            records = np.fromfile(path, dtype=T3P_RECORD_DTYPE)
            records["matrixIdx"][[0, -1]] = 256 * 12 + 245
            records.tofile(path)
        other = read()
        path = self.root / "other.json"
        save_report(path, other)
        result = compare_spots(comparison_input(first, "current"), load_comparison(path), "P1")
        self.assertFalse(result["same_pixel"])
        self.assertEqual(
            [[p["hits"] for p in r["pixels"]] for r in result["measurements"]], [[4, 0], [0, 4]]
        )
        for k in range(11):
            self.assertGreater(len(list(spot_rows(a, k))), 1)

    def test_variable_recovery_and_pre_cut_history(self):
        data = self.data()
        with patch("analysis.pixel_recovery.CHUNK", 2):
            r = pixel_report(data, self.cfg, 10, 10, segment_s=1e-6, supplied_hz=1e6)
        self.assertEqual(r["hits"], 4)
        self.assertEqual(r["gap_stats"]["gaps"], 2)
        self.assertEqual(r["gap_stats"]["p50"], 3000)
        self.assertEqual(r["tot_median_ns"], 500)
        self.assertEqual(r["tot_mean_ns"], 500)
        self.assertAlmostEqual(r["busy_fraction"], 0.39)
        self.assertEqual(r["density"].sum(), 2)
        self.assertEqual(r["pulse_counts"][17], 2)
        self.assertEqual(r["pulse_counts"][23], 2)
        self.assertEqual(r["wait_counts"].sum(), 2)
        self.assertEqual(r["wait_counts"][np.searchsorted(r["wait_edges_ns"], 2100, side="right") - 1], 2)
        self.assertAlmostEqual(
            sum(q["busy_fraction"] * (q["end_s"] - q["start_s"]) for q in r["segments"]), 3.9e-6, places=15
        )
        for k, rate in [
            ("observed_reference", 4e5),
            ("supplied", 1e6),
            ("inferred_nonparalyzable", 4e5 / 0.61),
        ]:
            self.assertAlmostEqual(
                r["probabilities"][k], 1 - np.mean(np.exp(-rate * np.array([900, 1050]) * 1e-9))
            )
        cut = pixel_report(data, replace(self.cfg, start_s=0.5e-6), 10, 10, acquisitions=[0])
        self.assertEqual(cut["hits"], 1)
        self.assertEqual(cut["gap_stats"]["gaps"], 1)
        self.assertAlmostEqual(cut["busy_fraction"], (425 + 1050) / 4500)
        for k in range(10):
            self.assertGreater(len(list(pixel_rows(r, k))), 1)
        with patch("analysis.pixel_recovery.EXACT_LIMIT", 1):
            self.assertEqual(pixel_report(data, self.cfg, 10, 10)["gap_stats"], r["gap_stats"])

    def test_exclusions_and_unknown(self):
        rec = np.fromfile(self.paths[0], dtype=T3P_RECORD_DTYPE)
        rec["tot"][0] = 1023
        rec.tofile(self.paths[0])
        data = self.data()
        cfg = replace(self.cfg, start_s=2e-6)
        r = pixel_report(data, cfg, 10, 10)
        self.assertEqual(r["short_gaps"], 1)
        self.assertEqual(r["overlaps"], 1)
        self.assertEqual(r["saturated"], 0)
        self.assertEqual(r["acquisitions"][0]["saturated_history"], 1)
        self.assertEqual(r["eligible_hits"], 2)
        self.assertAlmostEqual(r["hit_coverage"], 2 / 3)
        self.assertIsNone(r["probabilities"]["inferred_nonparalyzable"])
        report = dead_time_report(data, cfg, layout(), spots=self.spots)
        p = report["spots"]["regions"]["P1"]["pixels"][0]
        self.assertAlmostEqual(p["coverage"], 2 / 3)
        self.assertEqual(report["spots"]["regions"]["P1"]["excluded_hits"]["both"], 1)
        self.assertEqual(p["audit"][0]["overlap_history"], 1)
        self.assertEqual(p["audit"][0]["saturated_history"], 1)

        def warn(*args, **kwargs):
            t, tot, idx, diag = load_advacam_t3p(*args, **kwargs)
            diag["warnings"] = ["Review clock"]
            return t, tot, idx, diag

        with patch("analysis.dead_time_diagnostics.load_advacam_t3p", warn):
            flagged = pixel_report(data, cfg, 10, 10, acquisitions=[1])
            self.assertEqual(flagged["hit_coverage"], 1)
            self.assertIsNone(flagged["probabilities"]["inferred_nonparalyzable"])
        Path(self.paths[0] + ".info").unlink()
        self.paths = self.paths[:1]
        unknown = pixel_report(self.data(), cfg, 10, 10)
        self.assertIsNone(unknown["raw_hz"])
        self.assertIsNone(unknown["busy_fraction"])
        self.assertIsNone(unknown["probabilities"]["inferred_nonparalyzable"])
        self.assertEqual(unknown["hits"], 1)

    def test_read_only_production_and_qa(self):
        data = self.data()
        rois = layout()
        args = ("test", 0.0, 1e-5, 1e-6, 13.0, 32.0)
        originals = {k: getattr(data, k).copy() for k in (*COLUMNS, "acquisition_index")}
        first, second = [str(self.root / name) for name in ("before.h5", "after.h5")]
        export_processed_hdf5(first, data, *args)
        cfg = PairConfig(0, 1e-5, 13.0, 32.0)
        pairs = pair_report(data, cfg, rois=rois, cross=CrossPorts())
        pixel = pixel_report(data, self.cfg, 10, 10, rois=rois)
        raw = dead_time_report(data, self.cfg, rois, spots=self.spots)
        qa = build_report(
            data,
            pairs["settings"],
            rois=rois,
            completed=dict(dead_time=raw, pixel_recovery=pixel, photon_pairs=pairs),
        )
        for key in ("dead_time", "pixel_recovery", "photon_pairs"):
            self.assertEqual(qa["diagnostics"][key]["status"], "available")
        path = self.root / "qa.json"
        save_report(path, qa)
        self.assertEqual(json.loads(path.read_text())["diagnostics"]["pixel_recovery"]["report"]["hits"], 4)
        for k, v in originals.items():
            np.testing.assert_array_equal(getattr(data, k), v)
        export_processed_hdf5(second, data, *args)
        compare_hdf5(self, first, second)
        with self.assertRaises(InterruptedError):
            pixel_report(data, self.cfg, 10, 10, cancelled=lambda: True)
