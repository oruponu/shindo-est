# Copyright 2026 oruponu
# SPDX-License-Identifier: MIT
"""Tests the values, cross-fitting, and saving of the station term."""

import dataclasses
import pathlib
import tempfile
import unittest

import numpy as np

from training import station_term
from training.tests import synthetic

# Expected values from the experiment's implementation, not from fit.
_VALUES = [
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    -0.025297565707046703, 0.009654742595806658, -0.0059868770092924095,
    -0.008206754478491817, -0.0007565235207007188, 0.0, 0.0,
]
_WEIGHT = [
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    7.32954334089105, 14.287252543374443, 7.329543340888447,
    6.700181582498212, 6.460318297015629, 0.0, 0.0,
]
_FOLD = [
    2, 4, 3, 0, 2, 3, 0, 2, 3, 2, 3, 2, 4, 4, 1, 0, 2, 1, 4, 3, 0, 2, 3, 3, 4,
    2, 1, 0, 3, 1, 4, 2, 2, 0, 1, 3, 1, 1, 2, 3, 3, 4, 0, 3, 4, 2, 0, 2, 4, 1,
    4, 1, 3, 2, 0, 3, 0, 0, 0, 3, 0, 0, 4, 1, 3, 4, 2, 1, 0, 0, 3, 2, 2, 2, 3,
    2, 1, 2, 4, 0, 0, 1, 0, 4, 1, 1, 3, 0, 4, 0, 4, 4, 3, 0, 1, 2, 2, 4, 2, 3,
    1, 1, 0, 0, 4, 4, 1, 3, 0, 1, 2, 1, 1, 4, 3, 3, 3, 2, 1, 2, 1, 3, 3, 0, 0,
    3, 4, 0, 4, 1, 1, 4, 4, 4, 0, 3, 0, 2, 4, 1, 2, 4, 3, 1, 0, 2, 4, 4, 2, 3,
    0, 4, 1, 1, 2, 1,
]


class StationTermTest(unittest.TestCase):
    """Fits the term on the synthetic dataset."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.data = synthetic.grid_dataset(last_year=2016)
        cls.rows = np.flatnonzero(
            ~cls.data.station_held_out[cls.data.row_station]
        )
        cls.terms = station_term.fit(cls.data, cls.rows)

    def test_fit_matches_the_values_of_the_experiment(self):
        np.testing.assert_allclose(
            self.terms.values[station_term.FOLDS], _VALUES, rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(
            self.terms.weight, _WEIGHT, rtol=1e-12, atol=0
        )
        np.testing.assert_array_equal(self.terms.fold, _FOLD)

    def test_each_fold_leaves_out_its_quakes(self):
        for fold in range(station_term.FOLDS):
            left_out = self.terms.fold[self.data.row_quake[self.rows]] == fold
            without = station_term.fit(self.data, self.rows[~left_out])
            np.testing.assert_allclose(
                self.terms.values[fold],
                without.values[station_term.FOLDS],
                rtol=0,
                atol=1e-12,
            )
            rows = self.rows[left_out]
            stations = self.data.row_station[rows]
            np.testing.assert_allclose(
                self.terms.of(self.data.row_quake[rows], stations),
                without.values[station_term.FOLDS, stations],
                rtol=0,
                atol=1e-12,
            )

    def test_quakes_outside_the_rows_read_the_full_value(self):
        outside = np.array([0, 1])
        kept = self.rows[~np.isin(self.data.row_quake[self.rows], outside)]
        terms = station_term.fit(self.data, kept)
        np.testing.assert_array_equal(
            terms.fold[outside], [station_term.FOLDS] * 2
        )
        stations = np.arange(len(self.data.station_number))
        for quake in outside:
            np.testing.assert_array_equal(
                terms.of(np.full(len(stations), quake), stations),
                terms.values[station_term.FOLDS],
            )

    def test_a_quake_without_usable_rows_reads_the_full_value(self):
        quake = 0
        weight = self.data.weight.copy()
        weight[self.data.row_quake == quake] = 2
        data = dataclasses.replace(self.data, weight=weight)
        terms = station_term.fit(data, self.rows)
        self.assertEqual(terms.fold[quake], station_term.FOLDS)

    def test_rows_out_of_quake_order_are_refused(self):
        with self.assertRaisesRegex(ValueError, "order"):
            station_term.fit(self.data, self.rows[::-1])

    def test_stations_without_rows_are_zero(self):
        without = np.setdiff1d(
            np.arange(len(self.data.station_number)),
            self.data.row_station[self.rows],
        )
        self.assertGreater(len(without), 0)
        self.assertFalse(self.terms.values[:, without].any())
        self.assertFalse(self.terms.weight[without].any())

    def test_a_station_that_shakes_more_has_a_positive_term(self):
        # A station with a nonzero _WEIGHT.
        station = 13
        raised = self.data.observed.copy()
        rows = self.data.row_station == station
        raised[rows & self.data.felt] += 0.5
        data = dataclasses.replace(self.data, observed=raised)
        terms = station_term.fit(data, self.rows)
        before = self.terms.values[station_term.FOLDS, station]
        after = terms.values[station_term.FOLDS, station]
        self.assertGreater(after, 0)
        self.assertGreater(after, before)

    def test_folds_are_fixed(self):
        again = station_term.fit(self.data, self.rows)
        np.testing.assert_array_equal(again.fold, self.terms.fold)
        fold = self.terms.fold
        sizes = np.bincount(fold[fold < station_term.FOLDS])
        self.assertLessEqual(sizes.max() - sizes.min(), 1)

    def test_terms_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "terms.npz"
            self.terms.save(path)
            loaded = station_term.Terms.load(path)
        np.testing.assert_array_equal(loaded.values, self.terms.values)
        np.testing.assert_array_equal(loaded.weight, self.terms.weight)
        np.testing.assert_array_equal(loaded.fold, self.terms.fold)

    def test_replace_column_changes_only_its_column(self):
        rng = np.random.default_rng(7)
        values = rng.random(
            (len(self.rows), len(station_term.FEATURE_NAMES)), np.float32
        )
        original = values.copy()
        quakes = self.data.row_quake[self.rows]
        stations = self.data.row_station[self.rows]

        self.terms.replace_column(values, quakes, stations)

        self.assertEqual(station_term.COLUMN, 10)
        np.testing.assert_array_equal(
            values[:, station_term.COLUMN],
            np.float32(self.terms.of(quakes, stations)),
            strict=True,
        )
        np.testing.assert_array_equal(
            np.delete(values, station_term.COLUMN, axis=1),
            np.delete(original, station_term.COLUMN, axis=1),
            strict=True,
        )

    def test_table_has_the_stations_with_a_weight(self):
        data = dataclasses.replace(
            self.data, station_number=self.data.station_number[:4]
        )
        values = np.ones((station_term.FOLDS + 1, 4))
        # The last station has a weight, though its term is 0.
        values[station_term.FOLDS] = [0.0, 3.2e-05, -0.25, 0.0]
        terms = station_term.Terms(
            values=values,
            weight=np.array([0.0, 2.0, 0.5, 1.5]),
            fold=self.terms.fold,
        )

        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "terms.csv"
            station_term.write_table(path, data, terms)
            written = path.read_bytes()

        _, second, third, fourth = data.station_number
        expected = (
            f"number,station_term\n{second},3.2e-05\n{third},-0.25\n"
            f"{fourth},0.0\n"
        )
        self.assertEqual(written, expected.encode("ascii"))

    def test_table_values_read_back(self):
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "terms.csv"
            station_term.write_table(path, self.data, self.terms)
            lines = path.read_text(encoding="ascii").splitlines()

        read = np.array([float(line.split(",")[1]) for line in lines[1:]])
        full = self.terms.values[station_term.FOLDS][self.terms.weight > 0]
        np.testing.assert_array_equal(
            read.view(np.int64), full.view(np.int64), strict=True
        )


if __name__ == "__main__":
    unittest.main()
