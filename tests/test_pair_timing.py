"""Independent pair enumeration, finite tick model and binary-file regression."""
import csv
from dataclasses import replace
from itertools import combinations, product
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from analysis.histograms import rebin_neighbor_dt_histogram
from analysis.pair_histograms import TICK_NS, tick_exposure
from analysis.pair_timing import DETECTOR, PairConfig, pair_report
from analysis.port_diagnostics import PortROIs
from analysis.spatial_spectra import Region, union_region
from core.reconstruction import process_dataset
from core.t3p_reader import T3P_RECORD_DTYPE
from data_export.diagnostics_export import build_report
from data_export.hdf5_export import export_processed_hdf5
from data_export.pair_export import save_pairs
from test_integration import compare_hdf5
from test_window_sensitivity import COLUMNS, synthetic_files

H = TICK_NS * 1e-9
BOXES = ((0, 3, 0, 3), (3, 5, 0, 3), (255, 257, 0, 2), None, (300, 304, 0, 4), None)
ROIS = PortROIs("example.json", "synthetic", False, BOXES, tuple(reversed(BOXES)))


def photons(ticks, coords, duration=16 * H, energy=None, bad=None):
    n = len(ticks)
    x = np.array([p[0] for p in coords], float)
    return SimpleNamespace(
        toa_s=np.array(ticks) * H, x=x, y=np.array([p[1] for p in coords], float),
        chip_id=(x // 256).astype(np.int16),
        energy_keV=np.full(n, 25.) if energy is None else np.array(energy, float),
        bad_energy_pixels=np.zeros(n, int) if bad is None else np.array(bad),
        acquisition_index=np.zeros(n, np.uint32),
        acquisition_metadata=[dict(configured_duration_s=duration)],
        active_window_starts_s=[0.], t3p_files=["first.t3p"], timeline_mode="contiguous",
        calibration_sha256="xml", skirt_threshold_fallback_applied=True,
        charge_window_ns=173., recommended_charge_window_ns=175., maximum_span_ns=276.)


def categories(p, q, boxes=BOXES):
    """Geometric predicates independent of the lookup and compiled code."""
    def port(pixel):
        for i, box in enumerate(boxes, 1):
            if box and box[0] <= pixel[0] < box[1] and box[2] <= pixel[1] < box[3]:
                return i
        return None
    a, b = port(p), port(q)
    chip = (p[0] < 256) == (q[0] < 256)
    adjacent = chip and max(abs(x - y) for x, y in zip(p, q)) == 1
    return np.array([p == q, adjacent, a is not None and a == b and p != q and not adjacent,
                     chip and None not in (a, b) and a != b, not chip, {a, b} == {2, 5}, True], int)


def measured(report):
    return np.array([row["measured"] for row in report["series"]])


class PhotonPairTests(unittest.TestCase):
    cfg = PairConfig(0., 1., 13., 32., maximum_ns=4 * TICK_NS)

    def test_analytical_categories_boundaries_and_all_pairs(self):
        coords = [(0, 0), (0, 0), (1, 1), (2, 0), (3, 0), (300, 0)]
        data = photons([0, 0, 1, 2, 3, 4], coords)
        r = pair_report(data, self.cfg, rois=ROIS)
        np.testing.assert_array_equal(measured(r), [
            [1, 0, 0, 0], [0, 4, 0, 0], [0, 0, 2, 0], [0, 1, 1, 2],
            [0, 1, 1, 1], [0, 1, 0, 0], [1, 5, 4, 3]])
        self.assertEqual(r["series"][-1]["zero_delay_pairs"], 1)
        self.assertEqual(r["series"][-1]["measured"].sum(), 13)
        for s in r["series"]:
            self.assertAlmostEqual(np.dot(s["density_per_ns"], np.diff(r["edges_ns"])), 1.)
        self.assertEqual(r["charge_window_ns"], 173.)
        self.assertEqual(r["recommended_charge_window_ns"], 175.)
        self.assertEqual(r["maximum_span_ns"], 276.)

    def test_random_measured_and_poisson_against_enumeration(self):
        rng = np.random.default_rng(729)
        pool = [(0, 0), (0, 1), (1, 1), (2, 2), (3, 2), (255, 1),
                (256, 0), (256, 1), (301, 2), (301, 3), (511, 255)]
        ticks = np.sort(rng.integers(0, 10, 90))
        coords = [pool[k] for k in rng.integers(len(pool), size=len(ticks))]
        data = photons(ticks, coords, 9.5 * H)
        for width, layout in ((TICK_NS, 0), (2., 1), (0.7, 0), (4.3, 1)):
            cfg = replace(self.cfg, layout=layout, bin_ns=width, maximum_ns=19.1)
            with patch("analysis.pair_timing.CHUNK", 7):
                r = pair_report(data, cfg, rois=ROIS)
            edges = r["edges_ns"]
            observed = np.zeros_like(measured(r))
            expected = np.zeros_like(observed, float)
            # Enumerate every unordered event pair, then independently every
            # ordered pixel pair × ordered pair of model slots (weight 1/2).
            boxes = ROIS.sets[layout]
            for i, j in combinations(range(len(coords)), 2):
                k = np.searchsorted(edges, (ticks[j] - ticks[i]) * TICK_NS, side="right") - 1
                observed[:, k] += categories(coords[i], coords[j], boxes)
            slots = [1.] * 9 + [.5]
            for p, q in product(pool, repeat=2):
                weight = coords.count(p) * coords.count(q) / (2 * sum(slots)**2)
                spatial = categories(p, q, boxes)
                for i, j in product(range(len(slots)), repeat=2):
                    k = np.searchsorted(edges, abs(j - i) * TICK_NS, side="right") - 1
                    expected[:, k] += weight * slots[i] * slots[j] * spatial
            np.testing.assert_array_equal(measured(r), observed)
            for s, model in zip(r["series"], expected):
                np.testing.assert_allclose(s["expected"], model, atol=1e-12)
                for value, obs, exp in zip(s["observed_over_expected"], s["measured"], model):
                    if exp:
                        self.assertAlmostEqual(value, obs / exp)
                    else:
                        self.assertIsNone(value)

    def test_first_bin_and_truncated_exposure(self):
        edges = TICK_NS * np.arange(7)
        np.testing.assert_allclose(tick_exposure(edges, 4 * H) / H**2, [2, 3, 2, 1, 0, 0])
        np.testing.assert_allclose(tick_exposure(edges, H / 2) / H**2, [.125, 0, 0, 0, 0, 0])
        data = photons([1, 1, 1], [(3, 1), (3, 1), (301, 2)], 4 * H)
        r = pair_report(data, self.cfg, rois=ROIS)
        np.testing.assert_array_equal(measured(r)[:, 0], [1, 0, 0, 0, 2, 2, 3])
        self.assertAlmostEqual(r["series"][-1]["expected"][0], 9 / 8)
        self.assertAlmostEqual(r["series"][5]["expected"][0], 4 / 8)

    def test_time_energy_validity_and_overlap(self):
        data = photons(range(8), [(0, 0)] * 7 + [(3, 1)], duration=8 * H,
                       energy=[25, 13, 32, 12, 33, np.nan, 14, 13], bad=[0] * 6 + [1, 0])
        a = Region("a", ((0, 2, 0, 2),))
        b = Region("b", ((0, 3, 0, 1), (3, 4, 1, 2)))
        for pop, n in (("selected", 2), ("all", 6), ("valid", 4)):
            cfg = replace(self.cfg, start_s=H, end_s=6 * H, population=pop, maximum_ns=100.)
            r = pair_report(data, cfg, (a, b), ROIS)
            self.assertEqual(r["regions"][0]["count"], n)
            self.assertEqual(r["acquisitions"][0]["invalid_in_region"], 2)
            self.assertEqual(r["acquisitions"][0]["valid_outside_energy_range"], 2)
            self.assertEqual(measured(r)[-1].sum(), n * (n - 1) // 2)
            self.assertAlmostEqual(r["regions"][0]["rate_hz"] * 5 * H, n)

    def test_contiguous_and_gapped_files_have_independent_references(self):
        for offset in (4 * H, 600.):
            data = photons([2, 3, 4, 5, 6], [(0, 0)] * 5, 4 * H)
            data.toa_s[2:] = offset + np.arange(3) * H
            data.acquisition_index[2:] = 1
            data.acquisition_metadata.append(dict(configured_duration_s=8 * H))
            data.t3p_files.append("second.t3p")
            data.active_window_starts_s.append(offset)
            cfg = replace(self.cfg, end_s=offset + 8 * H)
            r = pair_report(data, cfg, rois=ROIS)
            np.testing.assert_array_equal(measured(r)[-1], [0, 3, 1, 0])
            expected = sum(tick_exposure(r["edges_ns"], a["selected_exposure_s"]) *
                           a["regions"]["Entire detector"]["rate_hz"]**2 for a in r["acquisitions"])
            np.testing.assert_allclose(r["series"][-1]["expected"], expected)
            self.assertAlmostEqual(r["selected_exposure_s"] / H, 12., places=4)
            only = pair_report(data, replace(cfg, acquisition=1), rois=ROIS)
            np.testing.assert_array_equal(measured(only)[-1], [0, 2, 1, 0])

    def test_excluded_gate_tail_and_missing_start(self):
        data = photons([1, 2, 5], [(0, 0)] * 3, 4 * H, energy=[25, 25, 45])
        selected = pair_report(data, self.cfg)
        self.assertTrue(selected["poisson"]["available"])
        self.assertEqual(selected["regions"][0]["count"], 2)
        self.assertFalse(pair_report(data, replace(self.cfg, population="all"))["poisson"]["available"])
        data.active_window_starts_s = []
        self.assertFalse(pair_report(data, self.cfg)["poisson"]["available"])

    def test_unavailable_and_empty(self):
        for duration in (None, 2 * H):
            data = photons([1, 3], [(1, 2)] * 2, duration)
            r = pair_report(data, self.cfg)
            self.assertFalse(r["poisson"]["available"])
            self.assertIsNone(r["series"][-1]["expected"])
            self.assertIsNone(r["series"][5]["measured"])
            self.assertEqual(r["series"][-1]["measured"].sum(), 1)
        empty = pair_report(photons([], []), self.cfg, rois=ROIS)
        self.assertTrue(empty["poisson"]["available"])
        self.assertEqual(measured(empty).sum(), 0)
        self.assertIsNone(empty["series"][0]["density_per_ns"])
        self.assertIsNone(empty["series"][0]["observed_over_expected"][0])
        with self.assertRaises(InterruptedError):
            pair_report(photons([], []), self.cfg, cancelled=lambda: True)
        with self.assertRaises(ValueError):
            replace(self.cfg, boundary="either").edges()
        self.assertEqual(len(replace(self.cfg, maximum_ns=20_000).edges()), 12_801)


class RawPairTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.xml, self.paths = synthetic_files(self.root)
        self.cfg = PairConfig(0., 1., 20., 26., "raw", 2., 500.)

    def data(self, mode="contiguous"):
        return process_dataset(str(self.root), str(self.xml), 167., 271., cpu_workers=1,
                               selected_files=self.paths, timeline_mode=mode)

    def test_raw_roi_edges_ties_and_acquisitions(self):
        # Raw geometry on both chips, a diagonal, repeats and an apparent
        # neighbor across the chip seam. No energy-qualified photons required.
        points = [(0, 0), (1, 1), (1, 1), (2, 1), (255, 1), (256, 1), (257, 2)]
        for path in self.paths:
            records = np.zeros(len(points), T3P_RECORD_DTYPE)
            for j, (x, y) in enumerate(points):
                records[j]["matrixIdx"] = 256*x+255-y if x < 256 else 65536+256*(511-x)+y
                records[j]["overflow"] = x // 256
                records[j]["toa"] = 1 if j < 3 else 2
                records[j]["tot"] = 1
            records.tofile(path)
        data = self.data()
        a = Region("one", ((0, 1, 0, 1),))
        b = Region("two", ((0, 2, 0, 2),))
        regions = (DETECTOR, a, b, union_region("both", (a, b)))
        with patch("analysis.pair_timing.CHUNK", 2):
            for boundary, totals in (("both", [10, 0, 4, 4]), ("either", [10, 4, 8, 8])):
                r = pair_report(data, replace(self.cfg, boundary=boundary, maximum_ns=10_000.), regions)
                np.testing.assert_array_equal(measured(r).sum(axis=1), totals)
                self.assertEqual(r["series"][0]["zero_delay_pairs"], 6)
                self.assertEqual(r["regions"][-1]["count"], 6)
        cfg = replace(self.cfg, start_s=25e-9, end_s=50e-9, bin_ns=TICK_NS)
        r = pair_report(data, cfg, regions)
        self.assertEqual(measured(r)[0, 0], 3)
        self.assertEqual(measured(r)[0, 16], 2)
        self.assertEqual(measured(pair_report(data, replace(cfg, end_s=49e-9)))[0].sum(), 2)
        self.assertEqual(measured(pair_report(data, replace(cfg, start_s=26e-9)))[0].sum(), 1)

    def test_raw_random_delays_against_enumeration(self):
        rng = np.random.default_rng(7931)
        n = 75
        coords = [(int(x), int(y)) for x, y in zip(rng.integers(253, 259, n), rng.integers(0, 4, n))]
        ticks = np.sort(rng.integers(1, 1200, n))
        records = np.zeros(n, T3P_RECORD_DTYPE)
        for j, (x, y) in enumerate(coords):
            records[j]["matrixIdx"] = 256*x+255-y if x < 256 else 65536+256*(511-x)+y
            records[j]["overflow"] = x // 256
            records[j]["toa"] = (ticks[j] + 15) // 16
            records[j]["ftoa"] = int(records[j]["toa"]) * 16 - ticks[j]
        records.tofile(self.paths[0])
        data = self.data()
        regions = [Region(str(k), ((253+k%5, 255+k%5, 0, 3), (254, 258, 2, 4)))
                   for k in range(32)]
        for boundary in ("both", "either"):
            cfg = replace(self.cfg, acquisition=0, bin_ns=3.125, maximum_ns=813., boundary=boundary)
            with patch("analysis.pair_timing.CHUNK", 11):
                r = pair_report(data, cfg, regions)
            for row, region in zip(r["series"], regions):
                mask = region.mask()
                delays = []
                for i, j in combinations(range(n), 2):
                    x, y = coords[i]
                    u, v = coords[j]
                    inside = [mask[y, x], mask[v, u]]
                    if (all(inside) if boundary == "both" else any(inside)):
                        if x // 256 == u // 256 and max(abs(x-u), abs(y-v)) == 1:
                            delays.append((ticks[j] - ticks[i]) * TICK_NS)
                np.testing.assert_array_equal(row["measured"], np.histogram(delays, r["edges_ns"])[0])

    def test_raw_legacy_edge_and_guard(self):
        for path in self.paths:
            records = np.fromfile(path, T3P_RECORD_DTYPE)
            records["toa"] = [0, 20, 80, 100, 150, 160, 190]
            records.tofile(path)
        data = self.data()
        for width in (TICK_NS, 2., 7.3):
            r = pair_report(data, replace(self.cfg, bin_ns=width))
            edges, counts = rebin_neighbor_dt_histogram(data, width)
            np.testing.assert_array_equal(r["edges_ns"], edges)
            np.testing.assert_array_equal(measured(r)[0], counts)
        with open(self.paths[0], "ab") as f:
            f.write(bytes(16))
        with self.assertRaisesRegex(ValueError, "file size changed"):
            pair_report(data, self.cfg)

    def test_strict_exports_qa_and_production_invariance(self):
        for mode in ("wall_clock", "contiguous"):
            data = self.data(mode)
            fields = (*COLUMNS, "acquisition_index", "neighbor_dt_counts", "neighbor_dt_fine_counts")
            before = {k: getattr(data, k).copy() for k in fields}
            first, second = [self.root / f"{mode}{x}.h5" for x in ("before", "after")]
            args = ("synthetic", 0., 2e-5, 1e-6, 20., 26.)
            export_processed_hdf5(str(first), data, *args)
            raw = pair_report(data, self.cfg, rois=ROIS)
            photon = pair_report(data, replace(self.cfg, population="selected", bin_ns=.8), rois=ROIS)
            for r in (raw, photon):
                out = self.root / "delays.json"
                save_pairs(out, r)
                report = json.loads(out.read_text())
                np.testing.assert_array_equal(report["series"][0]["measured"], measured(r)[0])
                self.assertEqual(report["roi"]["sha256"], "synthetic")
                out = self.root / "delays.csv"
                save_pairs(out, r)
                with out.open() as f:
                    meta = json.loads(f.readline()[2:])
                    self.assertEqual(meta["settings"], report["settings"])
                    rows = list(csv.DictReader(f))
                self.assertEqual(sum(int(row["measured"]) for row in rows), measured(r).sum())
                self.assertEqual(float(rows[-1]["right_ns"]), 500.)
            qa = build_report(data, photon["settings"], rois=ROIS,
                              completed=dict(raw_adjacent_pairs=raw, photon_pairs=photon))
            self.assertEqual(qa["diagnostics"]["photon_pairs"]["status"], "available")
            self.assertEqual(qa["diagnostics"]["raw_adjacent_pairs"]["status"], "available")
            for k in fields:
                np.testing.assert_array_equal(before[k], getattr(data, k))
            export_processed_hdf5(str(second), data, *args)
            compare_hdf5(self, str(first), str(second))
