import unittest
from dataclasses import replace
from itertools import product
from unittest.mock import patch

import numpy as np
from test_pair_timing import ROIS, H, photons

from analysis.counting_models import blocked_arm, output_ratio
from analysis.pair_histograms import TICK_NS, signed_reference
from analysis.pair_timing import CrossPorts, PairConfig, pair_report
from analysis.port_diagnostics import PortROIs


class CrossTests(unittest.TestCase):
    cfg = PairConfig(0.0, 1.0, 13.0, 32.0, maximum_ns=4 * TICK_NS)
    cross = CrossPorts(negative_ns=3 * TICK_NS, window_ns=4 * TICK_NS)

    def test_signed_companions_and_tail(self):
        a, b = (3, 0), (300, 0)
        data = photons([0, 1, 2, 2, 3, 4, 5, 8], [b, a, a, b, b, b, (0, 1), a])
        for chunk in [1, 2, 5, 100]:
            with patch("analysis.pair_timing.CHUNK", chunk):
                r = pair_report(data, self.cfg, rois=ROIS, cross=self.cross)
            row = r["series"][0]
            np.testing.assert_array_equal(row["measured"], [0, 1, 1, 1, 2, 2, 1])
            self.assertEqual(row["zero_delay_pairs"], 1)
            np.testing.assert_allclose(row["expected"], 12 * (16 - np.abs(np.arange(-3, 4))) / 256)
            np.testing.assert_allclose(
                row["observed_over_expected"].astype(float), row["measured"] / row["expected"]
            )
            for mode, pairs in [("centered", 7), ("fixed", 6)]:
                self.assertEqual(
                    r["companions"][mode],
                    dict(pairs=pairs, references=3, with_companion=2, probability=2 / 3),
                )
        swapped = replace(self.cross, reference=5, comparison=2)
        s = pair_report(data, self.cfg, rois=ROIS, cross=swapped)
        np.testing.assert_array_equal(s["series"][0]["measured"], row["measured"][::-1])
        self.assertEqual(s["companions"]["centered"]["probability"], 1.0)
        with self.assertRaises(ValueError):
            pair_report(data, self.cfg, rois=ROIS, cross=replace(self.cross, comparison=2))

    def test_random_cross_windows_multichunk(self):
        rng = np.random.default_rng(719)
        ticks = np.sort(rng.integers(0, 500, 320))
        labels = rng.choice([2, 5, 1], size=len(ticks), p=[0.72, 0.23, 0.05])
        data = photons(ticks, [{2: (3, 0), 5: (301, 1), 1: (0, 1)}[p] for p in labels], 500 * H)
        for width in (0.2, 7.3, 80 * TICK_NS, 10000):
            cross = replace(self.cross, window_ns=width, negative_ns=13.2)
            cfg = replace(self.cfg, bin_ns=0.7, start_s=5 * H, end_s=430 * H)
            with patch("analysis.pair_timing.CHUNK", 11):
                report = pair_report(data, cfg, rois=ROIS, cross=cross)
            times = [(ticks[(labels == p) & (ticks >= 5) & (ticks <= 430)] - 5) * TICK_NS for p in (2, 5)]
            ref, comp = times
            delta = comp[None, :] - ref[:, None]
            edges = report["edges_ns"]
            np.testing.assert_array_equal(
                report["series"][0]["measured"], np.histogram(delta[delta < edges[-1]], edges)[0]
            )
            for name, mask in [
                ("centered", np.abs(delta) <= width / 2),
                ("fixed", np.floor(ref[:, None] / width) == np.floor(comp[None, :] / width)),
            ]:
                q = report["companions"][name]
                self.assertEqual(q["pairs"], mask.sum())
                self.assertEqual(q["with_companion"], mask.any(axis=1).sum())

    def test_unrelated_tail_does_not_disable_cross_reference(self):
        data = photons([0, 1, 8], [(3, 0), (301, 1), (0, 0)], 4 * H)
        r = pair_report(data, self.cfg, rois=ROIS, cross=self.cross)
        self.assertTrue(r["poisson"]["available"])
        self.assertEqual(set(r["acquisitions"][0]["selected_by_port"]), {"2", "5"})

    def test_missing_exposure_and_empty(self):
        data = photons([1, 2], [(301, 0), (301, 1)], None)
        r = pair_report(data, self.cfg, rois=ROIS, cross=self.cross)
        self.assertIsNone(r["companions"]["centered"]["probability"])
        self.assertIsNone(r["series"][0]["expected"])
        self.assertFalse(r["poisson"]["available"])

    def test_explicit_ordered_slots_with_block_boundaries(self):
        for slots in (3.5, 4, 8, 8.25, 11.5, 12.0):
            w = np.diff(np.r_[np.arange(0, slots, 4), slots])
            counts = np.arange(1, 2 * len(w) + 1).reshape(-1, 2)
            edges = np.arange(-6.2, 6.4, 0.7)
            expected = np.zeros(len(edges) - 1)
            for i, j in product(range(int(np.ceil(slots))), repeat=2):
                lag = (j - i) * TICK_NS
                if edges[0] <= lag < edges[-1]:
                    k = np.searchsorted(edges, lag, side="right") - 1
                    expected[k] += (
                        counts[i // 4, 0]
                        * min(1, slots - i)
                        / w[i // 4]
                        * counts[j // 4, 1]
                        * min(1, slots - j)
                        / w[j // 4]
                    )
            np.testing.assert_allclose(signed_reference(edges, w * H, counts), expected, atol=1e-12)

    def test_distinct_acquisitions_no_spurious_pairs(self):
        data = photons([3, 4, 5, 6], [(3, 0), (301, 0), (3, 1), (301, 1)], 4 * H)
        data.acquisition_index[1:] = 1
        data.acquisition_metadata.append(dict(configured_duration_s=8 * H))
        data.t3p_files.append("other.t3p")
        data.active_window_starts_s.append(4 * H)
        r = pair_report(data, self.cfg, rois=ROIS, cross=self.cross)
        self.assertEqual(r["companions"]["centered"]["probability"], 0.5)
        self.assertEqual(r["companions"]["fixed"]["pairs"], 2)
        self.assertEqual(r["series"][0]["measured"].sum(), 2)
        np.testing.assert_allclose(r["series"][0]["expected"], 2 * (8 - np.abs(np.arange(-3, 4))) / 64)
        only = pair_report(data, replace(self.cfg, acquisition=0), rois=ROIS, cross=self.cross)
        self.assertEqual(only["companions"]["centered"]["probability"], 0.0)

    def test_output_and_energy_selection(self):
        boxes = (*ROIS.out[:-1], (400, 404, 0, 4))
        roi = PortROIs("", "", True, boxes, boxes)
        data = photons(
            [0, 1, 2, 3, 4, 5],
            [(3, 0), (301, 0), (255, 0), (400, 1), (3, 0), (3, 0)],
            8 * H,
            energy=[13, 32, 25, 25, 25, 50],
        )
        r = pair_report(
            data, self.cfg, rois=roi, cross=replace(self.cross, integration_s=4 * H, rate_block_s=4 * H)
        )
        self.assertEqual(r["output_ratio"]["D"], 2)
        self.assertAlmostEqual(r["output_ratio"]["counting_sigma"], 2 * np.sqrt(3.5))
        self.assertEqual([b["D"] for b in r["acquisitions"][0]["output_bins"]], [1, None])
        self.assertEqual(output_ratio([0, 1, 1, 1])["D"], 0)
        self.assertIsNone(output_ratio([1, 1, 1, 0])["D"])
        self.assertEqual(
            pair_report(data, replace(self.cfg, population="all"), rois=roi, cross=self.cross)[
                "output_ratio"
            ]["D"],
            3,
        )

    def test_blocked_arm(self):
        r = blocked_arm(1e6, 1000, 0, 2e6)
        self.assertAlmostEqual(r["points"]["assumed"]["p_none"], np.exp(-1))
        self.assertEqual(r["points"]["lower"]["p_additional"], 0)
        for q in r["limits"]:
            self.assertAlmostEqual(np.exp(-q["maximum_hz"] * 1e-6), q["required_none_percent"] / 100)
