# Copyright 2026 oruponu
# SPDX-License-Identifier: MIT
"""Tests the displayed intensity and the measures of a prediction."""

import dataclasses
import math
import unittest

import numpy as np

from training import evaluate


def _sigmoid(logit):
    return 1 / (1 + math.exp(-logit))


def _summary(felt, observed, display, weight=None, row_quake=None):
    """Summarizes rows whose displayed intensity is given directly.

    A probability of 0.9 keeps a regression value of 0.5 or more, and 0.1
    keeps one below 0.5, so the displayed intensity is the regression value.
    """
    if weight is None:
        weight = [1] * len(display)
    if row_quake is None:
        row_quake = [0] * len(display)
    shown = np.array(display, dtype=np.float64)
    return evaluate.summarize(
        row_quake=np.array(row_quake, dtype=np.int32),
        felt=np.array(felt, dtype=np.bool_),
        observed=np.array(observed, dtype=np.float32),
        weight=np.array(weight, dtype=np.float32),
        probability=np.where(shown >= 0.5, 0.9, 0.1),
        regression=shown,
    )


class DisplayTest(unittest.TestCase):

    def test_display_follows_the_hurdle(self):
        shown = evaluate.display(
            np.array([0.35, 0.3499, 0.9, 0.3499, 0.9]),
            np.array([0.2, 0.7, 4.2, 0.3, 0.1]),
            evaluate.PREVIOUS,
        )

        self.assertEqual(shown.tolist(), [0.5, 0.49, 4.2, 0.3, 0.5])

    def test_display_uses_the_values(self):
        values = evaluate.HurdleValues(
            felt_probability=0.6, felt_floor=1.0, unfelt_ceiling=0.2
        )

        shown = evaluate.display(
            np.array([0.6, 0.5]), np.array([0.7, 0.7]), values
        )

        self.assertEqual(shown.tolist(), [1.0, 0.2])
        self.assertEqual(
            evaluate.PREVIOUS, evaluate.HurdleValues(0.35, 0.5, 0.49, 1.5)
        )

    def test_display_with_no_offset_is_unchanged(self):
        shown = evaluate.display(
            np.array([0.35, 0.3499, 0.9, 0.3499, 0.9]),
            np.array([0.2, 0.7, 4.2, 0.3, 0.1]),
            evaluate.PREVIOUS,
            offset=0.0,
        )

        self.assertEqual(shown.tolist(), [0.5, 0.49, 4.2, 0.3, 0.5])

    def test_offset_moves_the_felt_decision(self):
        # The offset 0.2 raises the logit by 1.5 * 0.2 = 0.3.
        edge = math.log(0.35 / 0.65) - 0.3
        probability = np.array(
            [_sigmoid(edge + 1e-9), _sigmoid(edge - 1e-9), 0.0, 1.0]
        )
        regression = np.array([0.4, 0.2, 3.0, 0.0])

        shown = evaluate.display(
            probability, regression, evaluate.PREVIOUS, offset=0.2
        )
        gentle = evaluate.display(
            probability,
            regression,
            evaluate.HurdleValues(logit_per_intensity=1.0),
            offset=0.2,
        )

        np.testing.assert_allclose(shown, [0.6, 0.4, 0.49, 0.5], atol=1e-12)
        np.testing.assert_allclose(gentle, [0.49, 0.4, 0.49, 0.5], atol=1e-12)

    def test_offset_decision_includes_the_threshold(self):
        # The offset cancels the logit of 0.6 exactly, leaving the logit of
        # the threshold 0.5, which is 0.
        values = evaluate.HurdleValues(
            felt_probability=0.5, logit_per_intensity=1.0
        )
        offset = -(np.log(0.6) - np.log1p(-0.6))

        shown = evaluate.display(
            np.array([0.6]), np.array([0.0]), values, offset=offset
        )

        self.assertEqual(shown.tolist(), [0.5])

    def test_offset_with_a_threshold_of_0_or_1(self):
        probability = np.array([0.0, 0.99, 1.0])
        regression = np.zeros(3)

        shown = {
            threshold: evaluate.display(
                probability,
                regression,
                evaluate.HurdleValues(felt_probability=threshold),
                offset=0.2,
            )
            for threshold in (0.0, 1.0)
        }

        np.testing.assert_allclose(shown[0.0], [0.5, 0.5, 0.5])
        np.testing.assert_allclose(shown[1.0], [0.2, 0.2, 0.5])


class SummarizeTest(unittest.TestCase):

    def test_summarize_applies_the_offset(self):
        # With the offset 0.3, the second row turns felt: its logit rises by
        # 0.45 from logit(0.3), past logit(0.35).
        measures = evaluate.summarize(
            row_quake=np.zeros(2, dtype=np.int32),
            felt=np.ones(2, dtype=np.bool_),
            observed=np.array([1.0, 1.0], dtype=np.float32),
            weight=np.ones(2, dtype=np.float32),
            probability=np.array([0.9, 0.3]),
            regression=np.array([1.0, 0.2]),
            offset=0.3,
        )

        self.assertAlmostEqual(measures["felt_bias"], (0.3 - 0.5) / 2)
        self.assertEqual(measures["pod"], 1.0)

    def test_felt_errors(self):
        summary = _summary(
            felt=[True, True, True, True, False],
            observed=[1.0, 2.0, math.nan, 3.0, math.nan],
            display=[1.5, 2.5, 9.0, 4.0, 0.1],
            row_quake=[0, 0, 1, 1, 2],
        )

        self.assertEqual(summary["quakes"], 3)
        self.assertEqual(summary["felt_rows"], 3)
        self.assertAlmostEqual(summary["felt_bias"], 2 / 3)
        self.assertAlmostEqual(summary["felt_rmse"], math.sqrt(0.5))
        self.assertEqual(summary["strong4_rows"], 0)
        self.assertIsNone(summary["strong4_bias"])
        self.assertIsNone(summary["strong5_capture"])

    def test_weak_and_strong_metrics(self):
        summary = _summary(
            felt=[True] * 4,
            observed=[1.0, 2.0, 3.6, 4.6],
            display=[1.4, 2.6, 3.6, 4.4],
        )

        self.assertEqual(summary["weak_rows"], 2)
        self.assertAlmostEqual(summary["weak_bias"], 0.5)
        self.assertEqual(summary["weak_over_class"], 0.5)
        self.assertEqual(summary["strong4_rows"], 2)
        self.assertAlmostEqual(summary["strong4_bias"], -0.1, places=6)
        self.assertAlmostEqual(
            summary["strong4_rmse"], math.sqrt(0.02), places=6
        )
        self.assertEqual(summary["strong4_under_class"], 0.5)
        self.assertEqual(summary["strong5_rows"], 1)
        self.assertAlmostEqual(summary["strong5_bias"], -0.2, places=6)
        self.assertEqual(summary["strong5_capture"], 0.0)

    def test_classes_follow_the_edges(self):
        # A value on an edge belongs to the class above: 1.5 against 1.49 is
        # a class over, 2.5 is not weak, and 3.5 and 4.5 are strong.
        summary = _summary(
            felt=[True] * 5,
            observed=[4.5, 1.49, 2.0, 2.5, 3.5],
            display=[4.5, 1.5, 2.4, 2.5, 3.5],
        )

        self.assertEqual(summary["weak_rows"], 2)
        self.assertEqual(summary["weak_over_class"], 0.5)
        self.assertEqual(summary["strong4_rows"], 2)
        self.assertEqual(summary["strong5_rows"], 1)
        self.assertEqual(summary["strong5_capture"], 1.0)
        self.assertEqual(
            evaluate.CLASS_EDGES, (0.5, 1.5, 2.5, 3.5, 4.5, 5.0, 5.5, 6.0, 6.5)
        )

    def test_weighted_counts(self):
        weight = np.float32(33.3).item()
        summary = _summary(
            felt=[False, False, True, True, True, True],
            observed=[math.nan, math.nan, 4.0, 5.0, math.nan, 2.0],
            display=[3.6, 4.9, 4.6, 4.7, 4.8, 3.5],
            weight=[weight, weight, 1, 1, 1, 1],
        )

        self.assertAlmostEqual(summary["predicted5"], 3 + weight, places=5)
        self.assertAlmostEqual(
            summary["predicted5_wrong"], 1 + weight, places=5
        )
        self.assertAlmostEqual(
            summary["predicted4_observed2"], 1 + 2 * weight, places=5
        )

    def test_ets(self):
        # The hits are displayed at the felt floor, 0.5, and weigh 6.
        summary = _summary(
            felt=[True] * 5 + [False, True, False],
            observed=[1.0] * 5 + [math.nan, 1.0, math.nan],
            display=[0.5] * 5 + [1.0, 0.3, 0.0],
            weight=[1, 1, 1, 1, 2] + [2, 1, 91],
        )

        chance = (6 + 2) * (6 + 1) / 100
        self.assertAlmostEqual(
            summary["ets"], (6 - chance) / (6 + 2 + 1 - chance)
        )
        self.assertAlmostEqual(summary["pod"], 6 / 7)
        self.assertAlmostEqual(summary["far"], 2 / 8)

    def test_calibration(self):
        felt = np.array([False, True, False, True, True])
        weight = np.array([10, 2, 1, 1, 1], dtype=np.float32)
        probability = np.array([0.05, 0.1, 0.15, 1.0, 0.95])

        bins = evaluate.calibration(felt, weight, probability)
        summary = evaluate.summarize(
            row_quake=np.zeros(5, dtype=np.int32),
            felt=felt,
            observed=np.full(5, math.nan, dtype=np.float32),
            weight=weight,
            probability=probability,
            regression=np.zeros(5),
        )

        self.assertEqual(len(bins), 10)
        self.assertEqual((bins[1].low, bins[1].high), (0.1, 0.2))
        self.assertEqual((bins[0].weight, bins[0].felt), (10.0, 0.0))
        self.assertAlmostEqual(bins[0].probability, 0.05)
        self.assertEqual(bins[1].weight, 3.0)
        self.assertAlmostEqual(bins[1].probability, 0.35 / 3)
        self.assertAlmostEqual(bins[1].felt, 2 / 3)
        self.assertEqual((bins[9].weight, bins[9].felt), (2.0, 1.0))
        self.assertAlmostEqual(bins[9].probability, 0.975)
        self.assertEqual((bins[5].weight, bins[5].probability), (0.0, None))
        self.assertAlmostEqual(summary["calibration_total"], 2.8 / 4)


class ThresholdTest(unittest.TestCase):

    def test_sweep_thresholds(self):
        # The first row sits on the threshold, so it is predicted felt.
        felt = np.array([True, True, False, False])
        weight = np.array([1, 30, 1, 30], dtype=np.float32)
        probability = np.array([0.3, 0.2, 0.5, 0.6])
        epi = np.array([10.0, 120.0, 120.0, 400.0])

        scores = evaluate.sweep_thresholds(
            felt, weight, probability, epi, thresholds=(0.3,)
        )
        defaults = evaluate.sweep_thresholds(felt, weight, probability, epi)

        self.assertEqual(len(scores), 1)
        score = scores[0]
        self.assertEqual(score.threshold, 0.3)
        self.assertAlmostEqual(score.frequency_bias, 32 / 31)
        self.assertEqual(
            score.frequency_bias_by_distance, (1.0, None, 1 / 30, None, None)
        )
        # Hits 1, false alarms 31, misses 30, and 16 hits by chance.
        self.assertAlmostEqual(score.ets, (1 - 16) / (1 + 31 + 30 - 16))
        self.assertEqual(
            [score.threshold for score in defaults], list(evaluate.THRESHOLDS)
        )

    def test_sweep_thresholds_needs_felt_rows(self):
        with self.assertRaisesRegex(ValueError, "felt"):
            evaluate.sweep_thresholds(
                np.zeros(2, dtype=np.bool_),
                np.ones(2, dtype=np.float32),
                np.array([0.1, 0.6]),
                np.array([10.0, 20.0]),
            )

    def test_sweep_thresholds_refuses_unknown_distances(self):
        with self.assertRaisesRegex(ValueError, "distance"):
            evaluate.sweep_thresholds(
                np.ones(2, dtype=np.bool_),
                np.ones(2, dtype=np.float32),
                np.array([0.1, 0.6]),
                np.array([10.0, np.nan]),
            )

    def test_choose_threshold_balances_distance(self):
        # The sweep of the previous model: the ETS, the frequency bias, and
        # the least and the most frequency bias over the distance bins.
        table = (
            (0.20, 0.640, 1.32, 1.23, 1.45),
            (0.25, 0.658, 1.23, 1.13, 1.32),
            (0.30, 0.670, 1.16, 1.02, 1.20),
            (0.35, 0.677, 1.10, 0.93, 1.13),
            (0.40, 0.680, 1.04, 0.86, 1.10),
            (0.45, 0.678, 0.98, 0.79, 1.07),
            (0.50, 0.673, 0.93, 0.73, 1.04),
        )
        scores = [
            evaluate.ThresholdScore(threshold, ets, bias, (least, most))
            for threshold, ets, bias, least, most in table
        ]

        self.assertEqual(evaluate.choose_threshold(scores), 0.35)

    def test_choose_threshold_keeps_near_maximum_ets(self):
        scores = [
            evaluate.ThresholdScore(0.3, 0.700, 1.2, (1.2,)),
            evaluate.ThresholdScore(0.4, 0.694, 1.0, (1.0,)),
        ]

        self.assertEqual(evaluate.choose_threshold(scores), 0.3)

    def test_choose_threshold_looks_at_the_worst_bin(self):
        scores = [
            evaluate.ThresholdScore(0.3, 0.700, 1.25, (1.0, 1.5)),
            evaluate.ThresholdScore(0.4, 0.700, 1.25, (1.25, 1.25)),
        ]

        self.assertEqual(evaluate.choose_threshold(scores), 0.4)

    def test_choose_threshold_breaks_ties_by_ets(self):
        scores = [
            evaluate.ThresholdScore(0.3, 0.698, 1.0, (0.75, 1.25)),
            evaluate.ThresholdScore(0.4, 0.700, 1.25, (1.25,)),
            evaluate.ThresholdScore(0.5, 0.699, 0.75, (0.75,)),
        ]

        self.assertEqual(evaluate.choose_threshold(scores), 0.4)

    def test_choose_threshold_needs_scores(self):
        with self.assertRaises(ValueError):
            evaluate.choose_threshold([])


class SlopeTest(unittest.TestCase):

    def test_logit_slopes(self):
        # In the bin from 0.30, six felt rows (four from 0.6) and four unfelt
        # ones; the felt row without an instrumental intensity is left out.
        felt = np.array([True] * 7 + [False] * 4)
        observed = np.array(
            [0.5, 0.55, 0.6, 0.7, 1.2, 2.0, np.nan] + [np.nan] * 4,
            dtype=np.float32,
        )

        bins = evaluate.logit_slopes(
            felt, observed, np.ones(11, dtype=np.float32), np.full(11, 0.32)
        )

        self.assertEqual(
            [(slope_bin.low, slope_bin.high) for slope_bin in bins],
            [(0.25, 0.3), (0.3, 0.35), (0.35, 0.4), (0.4, 0.45), (0.45, 0.5)],
        )
        filled = bins[1]
        self.assertEqual(filled.weight, 10.0)
        self.assertAlmostEqual(filled.felt, 0.6)
        self.assertAlmostEqual(filled.above, 0.4)
        self.assertAlmostEqual(
            filled.slope, (math.log(0.6 / 0.4) - math.log(0.4 / 0.6)) / 0.1
        )
        for empty in (bins[0], *bins[2:]):
            self.assertEqual(
                (empty.weight, empty.felt, empty.above, empty.slope),
                (0.0, None, None, None),
            )

    def test_logit_slopes_weigh_the_rows_in_half_open_bins(self):
        # Each bin holds its low bound but not its high one, and 0.50 lies
        # above the last bin.
        probability = np.array(
            [np.nextafter(0.25, 0.0), 0.25, 0.25, 0.30, 0.30, 0.50]
        )
        felt = np.array([True, True, False, True, False, True])
        observed = np.array(
            [1.0, 1.0, np.nan, 0.5, np.nan, 1.0], dtype=np.float32
        )
        weight = np.array([1, 1, 3, 1, 3, 1], dtype=np.float32)

        bins = evaluate.logit_slopes(felt, observed, weight, probability)

        self.assertEqual(
            [slope_bin.weight for slope_bin in bins], [4.0, 4.0, 0.0, 0.0, 0.0]
        )
        self.assertEqual((bins[0].felt, bins[0].above), (0.25, 0.25))
        self.assertEqual((bins[1].felt, bins[1].above), (0.25, 0.0))

    def test_logit_slopes_without_a_finite_logit(self):
        # From 0.25, no row reaches 0.6; from 0.35, every row is felt.
        felt = np.array([True, True, False, False, True, True])
        observed = np.array(
            [0.5, 0.5, np.nan, np.nan, 1.0, 0.5], dtype=np.float32
        )
        probability = np.array([0.26, 0.26, 0.26, 0.26, 0.36, 0.36])

        bins = evaluate.logit_slopes(
            felt, observed, np.ones(6, dtype=np.float32), probability
        )

        self.assertEqual((bins[0].felt, bins[0].above), (0.5, 0.0))
        self.assertEqual((bins[2].felt, bins[2].above), (1.0, 0.5))
        self.assertEqual([slope_bin.slope for slope_bin in bins], [None] * 5)

    def test_choose_logit_slope(self):
        bins = [
            evaluate.SlopeBin(0.0, 1.0, 1.0, 0.5, 0.4, slope)
            for slope in (1.48, 1.57, None, 1.60)
        ]

        self.assertEqual(evaluate.choose_logit_slope(bins), 1.5)

    def test_choose_logit_slope_needs_a_slope(self):
        bins = [evaluate.SlopeBin(0.0, 1.0, 0.0, None, None, None)] * 2

        with self.assertRaises(ValueError):
            evaluate.choose_logit_slope(bins)


class BreakdownTest(unittest.TestCase):

    def test_breakdown(self):
        # The felt row without an instrumental intensity and the unfelt row
        # are not measured.
        felt = np.array([True, True, True, True, False])
        observed = np.array([1.0, 2.0, 3.0, np.nan, np.nan], dtype=np.float32)
        shown = np.array([1.5, 1.0, 3.5, 2.0, 0.3])
        depth = np.array([40.0, 40.0, 200.0, 200.0, 200.0])

        parts = evaluate.breakdown(
            felt, observed, shown, depth, evaluate.DEPTH_EDGES
        )

        empty = {"rows": 0, "bias": None, "rmse": None}
        self.assertEqual(
            parts,
            [
                {
                    "low": None,
                    "high": 60.0,
                    "rows": 2,
                    "bias": -0.25,
                    "rmse": math.sqrt(0.625),
                },
                {"low": 60.0, "high": 150.0, **empty},
                {
                    "low": 150.0,
                    "high": 300.0,
                    "rows": 1,
                    "bias": 0.5,
                    "rmse": 0.5,
                },
                {"low": 300.0, "high": None, **empty},
            ],
        )

    def test_breakdown_refuses_unknown_keys(self):
        with self.assertRaisesRegex(ValueError, "key"):
            evaluate.breakdown(
                np.ones(1, dtype=np.bool_),
                np.ones(1, dtype=np.float32),
                np.ones(1),
                np.array([np.nan]),
                evaluate.DEPTH_EDGES,
            )


class EmptyTest(unittest.TestCase):

    def test_no_rows(self):
        nothing = np.empty(0)

        summary = _summary(felt=[], observed=[], display=[])
        bins = evaluate.calibration(
            np.empty(0, dtype=np.bool_), nothing.astype(np.float32), nothing
        )
        maxima = evaluate.max_per_quake(
            np.empty(0, dtype=np.int32),
            nothing,
            np.empty(0, dtype=np.int32),
            nothing.astype(np.float32),
        )

        counts = (
            "quakes", "felt_rows", "weak_rows", "strong4_rows", "strong5_rows"
        )
        weights = ("predicted5", "predicted5_wrong", "predicted4_observed2")
        for name, value in summary.items():
            with self.subTest(name=name):
                if name in counts or name in weights:
                    self.assertEqual(value, 0)
                else:
                    self.assertIsNone(value)
        self.assertEqual([b.weight for b in bins], [0.0] * 10)
        self.assertEqual(maxima["max_quakes"], 0)
        with self.assertRaisesRegex(ValueError, "same length"):
            evaluate.bootstrap_rmse_difference(
                np.empty(0, dtype=np.int32), nothing, nothing
            )


class MaxPerQuakeTest(unittest.TestCase):

    def test_max_per_quake(self):
        maxima = evaluate.max_per_quake(
            candidate_quake=np.array([0, 0, 0, 1, 1, 2], dtype=np.int32),
            candidate_display=np.array([3.0, 4.8, 1.0, 2.0, 2.4, 5.0]),
            observed_quake=np.array([0, 0, 1, 1, 3], dtype=np.int32),
            observed=np.array([4.6, math.nan, 2.7, 1.0, 3.0], dtype=np.float32),
        )

        self.assertEqual(maxima["max_quakes"], 2)
        self.assertAlmostEqual(maxima["max_bias"], -0.05, places=6)
        self.assertAlmostEqual(maxima["max_rmse"], math.sqrt(0.065), places=6)
        self.assertEqual(maxima["max_under_class"], 0.5)

    def test_max_per_quake_without_pairs(self):
        maxima = evaluate.max_per_quake(
            candidate_quake=np.array([0], dtype=np.int32),
            candidate_display=np.array([1.0]),
            observed_quake=np.array([1], dtype=np.int32),
            observed=np.array([1.0], dtype=np.float32),
        )

        self.assertEqual(
            maxima,
            {
                "max_quakes": 0,
                "max_bias": None,
                "max_rmse": None,
                "max_under_class": None,
            },
        )


class BootstrapTest(unittest.TestCase):

    def setUp(self):
        super().setUp()
        rng = np.random.default_rng(1)
        self.row_quake = np.repeat(np.arange(20, dtype=np.int32), 5)
        self.error_a = rng.normal(scale=0.5, size=100)
        self.error_b = rng.normal(scale=0.4, size=100)

    def test_bootstrap_is_reproducible(self):
        first = evaluate.bootstrap_rmse_difference(
            self.row_quake, self.error_a, self.error_b
        )
        again = evaluate.bootstrap_rmse_difference(
            self.row_quake, self.error_a, self.error_b
        )
        other = evaluate.bootstrap_rmse_difference(
            self.row_quake, self.error_a, self.error_b, seed=1
        )
        same = evaluate.bootstrap_rmse_difference(
            self.row_quake, self.error_a, self.error_a, samples=50
        )

        self.assertEqual(first, again)
        self.assertNotEqual(first[1:], other[1:])
        self.assertEqual(first[0], other[0])
        self.assertEqual(same, (0.0, 0.0, 0.0))

    def test_bootstrap_difference_and_interval(self):
        difference, low, high = evaluate.bootstrap_rmse_difference(
            self.row_quake, self.error_a, self.error_b
        )

        self.assertAlmostEqual(
            difference,
            math.sqrt(np.mean(self.error_a**2))
            - math.sqrt(np.mean(self.error_b**2)),
        )
        self.assertLess(low, difference)
        self.assertLess(difference, high)

    def test_bootstrap_interval_follows_the_formula(self):
        draws = np.random.default_rng(0).integers(0, 20, size=(1000, 20))
        rows = np.arange(100).reshape(20, 5)
        differences = [
            math.sqrt(np.mean(self.error_a[rows[draw]] ** 2))
            - math.sqrt(np.mean(self.error_b[rows[draw]] ** 2))
            for draw in draws
        ]

        _, low, high = evaluate.bootstrap_rmse_difference(
            self.row_quake, self.error_a, self.error_b
        )

        expected = np.percentile(differences, [2.5, 97.5])
        self.assertAlmostEqual(low, expected[0])
        self.assertAlmostEqual(high, expected[1])

    def test_bootstrap_resamples_whole_quakes(self):
        # One quake holds every error of a, so a resample of quakes either
        # has it or not; the interval of a resample of rows would be narrow.
        error_a = np.zeros(100)
        error_a[:5] = 1.0

        _, low, high = evaluate.bootstrap_rmse_difference(
            self.row_quake, error_a, np.zeros(100)
        )

        self.assertEqual(low, 0.0)
        self.assertGreater(high, 0.3)


def _compare(row_quake, felt, observed, shown, other, weight=None, **keywords):
    """Compares two displays given directly."""
    if weight is None:
        weight = [1] * len(shown)
    return evaluate.paired_comparison(
        row_quake=np.array(row_quake, dtype=np.int32),
        felt=np.array(felt, dtype=np.bool_),
        observed=np.array(observed, dtype=np.float32),
        weight=np.array(weight, dtype=np.float32),
        shown=np.array(shown, dtype=np.float64),
        other_shown=np.array(other, dtype=np.float64),
        **keywords,
    )


class PairedComparisonTest(unittest.TestCase):

    def test_paired_comparison_of_the_same_display(self):
        shown = [1.0, 2.0, 0.2, 3.0, 0.2, 1.5]

        comparison = _compare(
            [0, 0, 1, 1, 2, 2],
            [True, True, False, True, False, True],
            [1.0, 2.5, np.nan, 3.0, np.nan, 1.0],
            shown,
            shown,
        )

        self.assertEqual(comparison.felt_rmse_difference, 0.0)
        self.assertEqual(comparison.felt_rmse_interval, (0.0, 0.0))
        self.assertEqual(comparison.ets_difference, 0.0)
        self.assertEqual(comparison.ets_interval, (0.0, 0.0))
        self.assertEqual(comparison.wins, 0)
        self.assertEqual(comparison.losses, 0)
        self.assertEqual(comparison.ties, comparison.felt_quakes)
        self.assertEqual(comparison.felt_quakes, 3)

    def test_paired_comparison_counts_the_better_quakes(self):
        # The last row of quake 30 is felt but has no instrumental intensity,
        # so it must not count as a felt row.
        comparison = _compare(
            [10, 10, 20, 20, 30, 30, 30],
            [True] * 7,
            [2.0, 2.0, 3.0, 3.0, 4.0, 4.0, np.nan],
            [2.0, 2.0, 3.0, 3.0, 4.5, 4.5, 1.0],
            [2.0, 2.0, 3.5, 3.5, 4.5, 4.5, 2.0],
        )

        self.assertEqual(comparison.quakes, 3)
        self.assertEqual(comparison.felt_quakes, 3)
        self.assertEqual(comparison.felt_rows, 6)
        self.assertEqual(comparison.wins, 1)
        self.assertEqual(comparison.losses, 0)
        self.assertEqual(comparison.ties, 2)
        self.assertEqual(comparison.top_quake, 20)
        self.assertEqual(comparison.difference_without_top, 0.0)
        self.assertLess(comparison.felt_rmse_difference, 0)
        self.assertAlmostEqual(
            comparison.felt_rmse,
            math.sqrt(0.25 * 2 / 6),
        )
        self.assertAlmostEqual(
            comparison.other_felt_rmse,
            math.sqrt(0.25 * 4 / 6),
        )

    def test_paired_comparison_names_the_least_bad_quake(self):
        comparison = _compare(
            [5, 5, 7, 7, 9, 9],
            [True] * 6,
            [2.0] * 6,
            [3.0, 3.0, 2.5, 2.5, 4.0, 4.0],
            [2.0, 2.0, 2.2, 2.2, 2.0, 2.0],
        )

        self.assertEqual(comparison.wins, 0)
        self.assertEqual(comparison.losses, 3)
        self.assertEqual(comparison.ties, 0)
        self.assertEqual(comparison.top_quake, 7)
        self.assertGreater(comparison.felt_rmse_difference, 0)
        self.assertGreater(comparison.difference_without_top, 0)

    def test_paired_comparison_leaves_out_the_top_quake(self):
        row_quake = np.array([4, 6, 6, 8, 8, 8])
        observed = np.full(6, 2.0)
        shown = observed + [0.5, 0.25, 0.0, 1.0, 0.5, 0.0]
        other = observed + [0.75, 1.0, 1.5, 0.25, 0.0, 0.5]
        kept = row_quake != 6

        comparison = _compare(row_quake, [True] * 6, observed, shown, other)

        self.assertEqual(comparison.top_quake, 6)
        self.assertAlmostEqual(
            comparison.difference_without_top,
            np.sqrt(np.mean((shown - observed)[kept] ** 2))
            - np.sqrt(np.mean((other - observed)[kept] ** 2)),
        )

    def test_paired_comparison_ranks_the_quakes_by_their_sums(self):
        # The squared error falls by 1 in each of the two rows of quake 10, and
        # by 1.5625 in the only row of quake 20.
        comparison = _compare(
            [10, 10, 20],
            [True] * 3,
            [1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
            [2.0, 2.0, 2.25],
        )

        self.assertEqual(comparison.top_quake, 10)

    def test_paired_comparison_with_one_felt_quake(self):
        alone = _compare([3], [True], [2.0], [2.5], [3.0])
        among_unfelt = _compare(
            [1, 3, 5],
            [False, True, False],
            [np.nan, 2.0, np.nan],
            [0.2, 2.5, 0.2],
            [0.2, 3.0, 0.2],
        )

        for comparison in (alone, among_unfelt):
            self.assertEqual(comparison.felt_quakes, 1)
            self.assertEqual(comparison.top_quake, 3)
            self.assertEqual(comparison.felt_rmse_difference, -0.5)
            self.assertEqual(comparison.felt_rmse_interval, (-0.5, -0.5))
            self.assertIsNone(comparison.difference_without_top)

    def test_paired_comparison_rmse_ignores_the_weights(self):
        comparison = _compare(
            [0, 1],
            [True, True],
            [2.0, 2.0],
            [2.0, 4.0],
            [2.0, 3.0],
            [1, 3],
        )

        self.assertAlmostEqual(comparison.felt_rmse, math.sqrt(2))
        self.assertAlmostEqual(comparison.other_felt_rmse, math.sqrt(0.5))

    def test_paired_comparison_ets(self):
        row_quake = [0, 0, 1, 1, 2, 2, 3]
        felt = [True, True, False, False, True, False, True]
        observed = [1.0, 1.0, np.nan, np.nan, 1.0, np.nan, 2.0]
        weight = [1, 1, 3, 5, 1, 2, 1]
        # The other display shows the unfelt rows 2 and 3 as felt, row 3 at
        # exactly 0.5, which counts as felt.
        shown = [1.0, 1.0, 0.2, 0.2, 0.5, 0.2, 2.0]
        other = [1.0, 1.0, 1.0, 0.5, 0.5, 0.2, 2.0]

        comparison = _compare(
            row_quake, felt, observed, shown, other, weight
        )

        for ets, display in (
            (comparison.ets, shown),
            (comparison.other_ets, other),
        ):
            expected = _summary(
                felt, observed, display, weight, row_quake
            )["ets"]
            self.assertAlmostEqual(ets, expected)
        self.assertGreater(comparison.ets, comparison.other_ets)
        self.assertAlmostEqual(
            comparison.ets_difference, comparison.ets - comparison.other_ets
        )
        self.assertGreater(comparison.ets_difference, 0)
        self.assertGreater(comparison.ets_interval[1], 0)

    def test_paired_comparison_with_an_unknown_intensity(self):
        # The station of quake 20 felt it, but its intensity is not known, so
        # the row counts in the ETS, as a miss in shown, but not in the felt
        # RMSE or the wins.
        comparison = _compare(
            [10, 20, 30],
            [True, True, False],
            [1.0, np.nan, np.nan],
            [1.0, 0.2, 0.2],
            [1.5, 1.0, 0.2],
        )

        self.assertAlmostEqual(comparison.ets, 0.25)
        self.assertAlmostEqual(comparison.other_ets, 1.0)
        self.assertEqual(comparison.quakes, 3)
        self.assertEqual(comparison.felt_quakes, 1)
        self.assertEqual(comparison.felt_rows, 1)
        self.assertEqual(
            (comparison.wins, comparison.losses, comparison.ties), (1, 0, 0)
        )

    def test_paired_comparison_resamples_the_ets(self):
        # Quake 0 alone is all hits in shown, whose ETS is then undefined,
        # but not in other. Quake 1 alone has no felt row and false alarms in
        # both, so the ETS is defined and the felt RMSE is not.
        row_quake = np.array([0, 0, 1, 1, 2, 2, 2])
        felt = np.array([True, True, False, False, True, True, False])
        observed = [1.0, 1.0, np.nan, np.nan, 1.0, 2.0, np.nan]
        weight = np.where(felt, 1.0, 1 / 0.03).astype(np.float32)
        shown = np.array([1.0, 1.0, 1.0, 0.2, 1.0, 0.2, 0.2])
        other = np.array([1.0, 0.2, 1.0, 1.0, 1.0, 2.0, 1.0])
        draws = np.random.default_rng(42).integers(0, 3, size=(3000, 3))

        def ets(display, rows):
            weights = weight[rows].astype(np.float64)
            predicted = display[rows] >= 0.5
            hits = weights[felt[rows] & predicted].sum()
            chance = (
                weights[predicted].sum()
                * weights[felt[rows]].sum()
                / weights.sum()
            )
            either = weights[felt[rows] | predicted].sum()
            if either == chance:
                return np.nan
            return (hits - chance) / (either - chance)

        resamples = [
            np.concatenate([np.flatnonzero(row_quake == i) for i in draw])
            for draw in draws
        ]
        differences = np.array(
            [ets(shown, rows) - ets(other, rows) for rows in resamples]
        )
        undefined = np.isnan(differences)

        comparison = _compare(
            row_quake, felt, observed, shown, other, weight
        )
        swapped = _compare(
            row_quake,
            felt,
            observed,
            shown=other,
            other=shown,
            weight=weight,
        )

        low, high = np.percentile(differences[~undefined], [2.5, 97.5])
        self.assertLess(low, high)
        self.assertAlmostEqual(comparison.ets_interval[0], low)
        self.assertAlmostEqual(comparison.ets_interval[1], high)
        self.assertEqual(undefined.sum(), (draws == 0).all(axis=1).sum())
        self.assertEqual(comparison.undefined_ets, undefined.sum())
        self.assertEqual(
            comparison.undefined_rmse, (draws == 1).all(axis=1).sum()
        )
        self.assertAlmostEqual(swapped.ets_interval[0], -high)
        self.assertAlmostEqual(swapped.ets_interval[1], -low)
        self.assertEqual(swapped.undefined_ets, undefined.sum())

    def test_paired_comparison_resamples_whole_quakes(self):
        rng = np.random.default_rng(7)
        sizes = [1, 2, 5, 9]
        row_quake = np.repeat(np.arange(4), sizes)
        observed = rng.uniform(1.0, 5.0, size=len(row_quake)).astype(
            np.float32
        )
        shown = observed + rng.normal(scale=0.5, size=len(row_quake))
        other = observed + rng.normal(scale=0.7, size=len(row_quake))
        shown_squares = np.bincount(row_quake, (shown - observed) ** 2)
        other_squares = np.bincount(row_quake, (other - observed) ** 2)
        draws = np.random.default_rng(42).integers(0, 4, size=(3000, 4))
        rows = np.array(sizes, dtype=np.float64)[draws].sum(axis=1)
        differences = (
            np.sqrt(shown_squares[draws].sum(axis=1) / rows)
            - np.sqrt(other_squares[draws].sum(axis=1) / rows)
        )

        comparison = _compare(
            row_quake, [True] * len(row_quake), observed, shown, other
        )
        again = _compare(
            row_quake, [True] * len(row_quake), observed, shown, other
        )

        low, high = np.percentile(differences, [2.5, 97.5])
        self.assertAlmostEqual(comparison.felt_rmse_interval[0], low)
        self.assertAlmostEqual(comparison.felt_rmse_interval[1], high)
        self.assertEqual(comparison, again)
        self.assertEqual(comparison.samples, 3000)
        self.assertEqual(comparison.undefined_rmse, 0)

    def test_paired_comparison_resamples_quakes_without_felt_rows(self):
        # A resample of quake 2 alone has no felt row to measure.
        row_quake = [0, 0, 1, 1, 1, 2, 2, 2]
        felt = [True, True, True, True, True, False, False, False]
        observed = [2.0, 2.0, 3.0, 3.0, 3.0] + [np.nan] * 3
        shown = [2.5, 2.5, 3.0, 3.0, 3.5, 0.2, 0.2, 0.2]
        other = [3.0, 3.0, 3.5, 3.5, 3.5, 0.2, 0.2, 0.2]
        error = np.array(shown) - np.array(observed)
        other_error = np.array(other) - np.array(observed)
        known = np.array(felt)
        draws = np.random.default_rng(42).integers(0, 3, size=(3000, 3))

        def squares(values):
            return np.bincount(
                [0, 0, 1, 1, 1, 2, 2, 2],
                np.where(known, values, 0.0) ** 2,
            )

        rows = np.array([2.0, 3.0, 0.0])[draws].sum(axis=1)
        defined = rows > 0
        shown_squares = squares(error)[draws].sum(axis=1)
        other_squares = squares(other_error)[draws].sum(axis=1)
        differences = (
            np.sqrt(shown_squares[defined] / rows[defined])
            - np.sqrt(other_squares[defined] / rows[defined])
        )

        comparison = _compare(row_quake, felt, observed, shown, other)

        low, high = np.percentile(differences, [2.5, 97.5])
        self.assertEqual(comparison.quakes, 3)
        self.assertEqual(comparison.felt_quakes, 2)
        self.assertEqual(
            (comparison.wins, comparison.losses, comparison.ties), (2, 0, 0)
        )
        self.assertGreater(comparison.undefined_rmse, 0)
        self.assertEqual(comparison.undefined_rmse, int((~defined).sum()))
        self.assertAlmostEqual(comparison.felt_rmse_interval[0], low)
        self.assertAlmostEqual(comparison.felt_rmse_interval[1], high)

    def test_paired_comparison_follows_the_seed(self):
        rng = np.random.default_rng(3)
        row_quake = np.repeat(np.arange(20), 3)
        observed = rng.uniform(1.0, 5.0, size=60).astype(np.float32)
        shown = observed + rng.normal(scale=0.5, size=60)
        other = observed + rng.normal(scale=0.7, size=60)
        squares = np.bincount(row_quake, (shown - observed) ** 2)
        other_squares = np.bincount(row_quake, (other - observed) ** 2)
        draws = np.random.default_rng(42).integers(0, 20, size=(3000, 20))
        differences = (
            np.sqrt(squares[draws].sum(axis=1) / 60)
            - np.sqrt(other_squares[draws].sum(axis=1) / 60)
        )

        comparison = _compare(row_quake, [True] * 60, observed, shown, other)
        reseeded = _compare(
            row_quake, [True] * 60, observed, shown, other, seed=1
        )

        low, high = np.percentile(differences, [2.5, 97.5])
        self.assertAlmostEqual(comparison.felt_rmse_interval[0], low)
        self.assertAlmostEqual(comparison.felt_rmse_interval[1], high)
        self.assertNotEqual(
            comparison.felt_rmse_interval, reseeded.felt_rmse_interval
        )

    def test_paired_comparison_without_felt_rows(self):
        self.assertIsNone(
            _compare(
                [0, 0, 1],
                [False, False, True],
                [np.nan, np.nan, np.nan],
                [0.2, 0.2, 1.0],
                [0.2, 1.0, 1.0],
            )
        )
        self.assertIsNone(
            _compare([0, 1], [False, False], [np.nan] * 2, [0.2] * 2, [0.2] * 2)
        )

    def test_paired_comparison_with_undefined_ets(self):
        # Every row is a hit in both displays, so the chance equals the hits
        # and the ETS is 0 / 0. With these weights, total * total / total is
        # not the total in floating point, which must not make the ETS defined.
        comparison = _compare(
            [0, 0, 1, 1],
            [True] * 4,
            [1.0, 2.0, 3.0, 4.0],
            [1.0, 2.0, 3.0, 4.5],
            [1.5, 2.0, 3.0, 4.0],
            [1.2, 2.7, 0.8, 1.9],
        )

        self.assertIsNone(comparison.ets)
        self.assertIsNone(comparison.other_ets)
        self.assertIsNone(comparison.ets_difference)
        self.assertIsNone(comparison.ets_interval)
        self.assertEqual(comparison.undefined_ets, comparison.samples)
        self.assertEqual(comparison.undefined_rmse, 0)
        self.assertIsNotNone(comparison.felt_rmse)
        self.assertIsNotNone(comparison.felt_rmse_interval)

    def test_paired_comparison_gives_plain_values(self):
        comparison = _compare(
            [0, 0, 1],
            [True, False, True],
            [1.0, np.nan, 2.0],
            [1.0, 0.2, 2.5],
            [1.5, 1.0, 2.0],
            samples=50,
        )

        self.assertEqual(comparison.samples, 50)
        for value in dataclasses.astuple(comparison):
            self.assertIsInstance(
                value, (int, float, tuple, type(None)), value
            )
            self.assertNotIsInstance(value, np.generic)
        for bound in comparison.felt_rmse_interval:
            self.assertIs(type(bound), float)

    def test_frequency_bias(self):
        felt = np.array([True, True, False, True])
        shown = np.array([1.0, 0.2, 0.5, 1.0])
        weight = np.array([1, 2, 3, 4], dtype=np.float32)

        self.assertEqual(
            evaluate.frequency_bias(felt, shown, weight), 8 / 7
        )
        self.assertIsNone(
            evaluate.frequency_bias(
                np.zeros(4, dtype=np.bool_), shown, weight
            )
        )


if __name__ == "__main__":
    unittest.main()
