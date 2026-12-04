# Copyright 2026 oruponu
# SPDX-License-Identifier: MIT
"""Tests training on a split and measuring the predictions."""

import dataclasses
import json
import pathlib
import tempfile
import unittest
from unittest import mock

import lightgbm
import numpy as np

from training import evaluate
from training import features
from training import hurdle
from training import runs
from training import selection
from training.tests import synthetic

_ROUNDS = 20
_INPUTS = {"split": "year"}
# The SHA-256 that LoadTest records for its ARV table.
_DIGEST = "a" * 64


class _Split(unittest.TestCase):
    """Builds the synthetic dataset, its year split, and a temporary place."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.data = synthetic.grid_dataset()
        cls.table = synthetic.arv_table()
        cls.split = selection.splits(
            cls.data, selection.rows(cls.data, cls.table)
        )[0]
        cls.eligible = selection.stations_with_arv(cls.data, cls.table)

    def setUp(self):
        super().setUp()
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.out = pathlib.Path(temporary.name) / "out"


class TrainerTest(_Split):

    def setUp(self):
        super().setUp()
        self.trainer = runs.Trainer(
            self.data,
            self.table,
            features.read_slabs(),
            threads=2,
            eligible=self.eligible,
        )
        self.settings = hurdle.Settings(max_rounds=_ROUNDS)

    def _train(self, trainer):
        trainer.train(self.split, self.settings, self.out, _INPUTS)

    def test_trainer_writes_the_files_and_the_record_last(self):
        self._train(self.trainer)

        self.assertEqual(
            sorted(path.name for path in self.out.iterdir()),
            sorted(runs.FILES),
        )
        record = json.loads((self.out / runs.RECORD).read_text())
        self.assertEqual(record["settings"], self.settings.parameters())
        self.assertEqual(record["inputs"], _INPUTS)

        failing = mock.patch.object(
            runs.Predictions, "save", side_effect=OSError("full")
        )
        with failing, self.assertRaises(OSError):
            self._train(self.trainer)
        self.assertFalse((self.out / runs.RECORD).exists())

    def test_trainer_trains_with_the_given_settings(self):
        settings = hurdle.Settings(learning_rate=0.1, max_rounds=7)
        stopping = mock.patch.object(hurdle, "fit", side_effect=RuntimeError)

        with stopping as fit, self.assertRaises(RuntimeError):
            self.trainer.train(self.split, settings, self.out, {})

        self.assertIs(fit.call_args.kwargs["settings"], settings)

    def test_trainer_takes_candidates_from_the_eligible_stations(self):
        _, stations = selection.candidates(
            self.data, self.split.test, self.eligible
        )
        left_out = stations[0]
        eligible = self.eligible.copy()
        eligible[left_out] = False

        self._train(dataclasses.replace(self.trainer, eligible=eligible))

        predicted = runs.Predictions.load(self.out / runs.PREDICTIONS)
        self.assertNotIn(left_out, predicted.candidate_station)
        np.testing.assert_array_equal(
            predicted.candidate_station,
            selection.candidates(self.data, self.split.test, eligible)[1],
        )

    def test_trainer_saves_what_it_predicts(self):
        batch = 97
        with mock.patch.object(runs, "_PREDICTION_BATCH", batch):
            self._train(self.trainer)

        rows = np.flatnonzero(self.split.test)
        quakes, stations = selection.candidates(
            self.data, self.split.test, self.eligible
        )
        self.assertGreater(min(len(rows), len(quakes)), 2 * batch)
        model = hurdle.Hurdle(
            *(
                lightgbm.Booster(model_file=self.out / name)
                for name in ("classifier.txt", "regressor.txt")
            )
        )
        predicted = runs.Predictions.load(self.out / runs.PREDICTIONS)

        np.testing.assert_array_equal(predicted.test_rows, rows)
        np.testing.assert_array_equal(predicted.candidate_quake, quakes)
        np.testing.assert_array_equal(predicted.candidate_station, stations)
        for part, pair_quakes, pair_stations in (
            ("test", self.data.row_quake[rows], self.data.row_station[rows]),
            ("candidate", quakes, stations),
        ):
            with self.subTest(part=part):
                values = selection.feature_matrix(
                    self.data,
                    pair_quakes,
                    pair_stations,
                    self.table,
                    features.read_slabs(),
                    threads=2,
                )
                probability, regression = model.predict(values)
                np.testing.assert_array_equal(
                    getattr(predicted, f"{part}_probability"), probability
                )
                np.testing.assert_array_equal(
                    getattr(predicted, f"{part}_regression"), regression
                )


class LoadTest(_Split):

    def setUp(self):
        super().setUp()
        trainer = runs.Trainer(
            self.data,
            self.table,
            features.read_slabs(),
            threads=2,
            eligible=self.eligible,
        )
        settings = hurdle.Settings(max_rounds=_ROUNDS)
        trainer.train(self.split, settings, self.out, {"arv": _DIGEST})
        self.candidates = selection.candidates(
            self.data, self.split.test, self.eligible
        )

    def _load(self, digest=_DIGEST):
        return runs.load(self.out, {"arv": digest}, self.split, self.candidates)

    def test_load_reads_the_predictions_of_the_split(self):
        predicted = self._load()

        np.testing.assert_array_equal(
            predicted.test_rows, np.flatnonzero(self.split.test)
        )
        np.testing.assert_array_equal(
            predicted.candidate_station, self.candidates[1]
        )

    def test_load_refuses_another_input_file(self):
        with self.assertRaisesRegex(ValueError, "trained on another arv"):
            self._load("b" * 64)

    def test_load_refuses_predictions_of_other_pairs(self):
        path = self.out / runs.PREDICTIONS
        original = runs.Predictions.load(path)
        for name in ("test_rows", "candidate_quake", "candidate_station"):
            with self.subTest(name=name):
                changed = getattr(original, name).copy()
                changed[0] += 1
                dataclasses.replace(original, **{name: changed}).save(path)
                with self.assertRaisesRegex(ValueError, "not of the split"):
                    self._load()
        original.save(path)
        self._load()


class DistancesTest(_Split):

    def test_distances_are_the_epi_feature_of_the_rows(self):
        rows = np.flatnonzero(self.split.test)[::7]
        values = selection.feature_matrix(
            self.data,
            self.data.row_quake[rows],
            self.data.row_station[rows],
            self.table,
            features.read_slabs(),
            threads=2,
        )

        epi = runs.distances(self.data, self.table, rows, threads=2)

        self.assertEqual(epi.dtype, np.float64)
        column = features.FEATURE_NAMES.index("epi")
        np.testing.assert_array_equal(epi, values[:, column])


class MarkdownTableTest(unittest.TestCase):

    def test_markdown_table(self):
        lines = runs.markdown_table(
            ("Name", "Value", "Count", "Flag"),
            [("a", 0.12345, 3, True), ("b", None, 0, False)],
        )

        self.assertEqual(
            lines,
            [
                "| Name | Value | Count | Flag |",
                "|---|---|---|---|",
                "| a | 0.123 | 3 | True |",
                "| b | - | 0 | False |",
                "",
            ],
        )


class RevisionTest(unittest.TestCase):

    def test_revision_counts_untracked_files(self):
        def git(*arguments):
            return "abc\n" if arguments[0] == "rev-parse" else "?? new.py\n"

        with mock.patch.object(runs, "_git", side_effect=git) as called:
            self.assertEqual(runs.revision(), ("abc", True))

        self.assertIn(
            mock.call("status", "--porcelain", "--untracked-files=normal"),
            called.call_args_list,
        )


class CompleteTest(unittest.TestCase):

    def setUp(self):
        super().setUp()
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = pathlib.Path(temporary.name)
        for name in runs.FILES:
            (self.directory / name).write_text("", encoding="ascii")
        self._write_record(json.dumps({"inputs": _INPUTS}))

    def _write_record(self, text):
        (self.directory / runs.RECORD).write_text(text, encoding="ascii")

    def test_complete_needs_every_file_and_the_same_inputs(self):
        self.assertTrue(runs.complete(self.directory, _INPUTS))
        self.assertFalse(
            runs.complete(self.directory, {**_INPUTS, "split": "other"})
        )
        self.assertFalse(runs.complete(self.directory / "nowhere", _INPUTS))
        for name in runs.FILES:
            if name == runs.RECORD:
                continue
            with self.subTest(missing=name):
                path = self.directory / name
                path.unlink()
                self.assertFalse(runs.complete(self.directory, _INPUTS))
                path.write_text("", encoding="ascii")
        # A record cut off while writing counts as not trained.
        self._write_record("{")
        self.assertFalse(runs.complete(self.directory, _INPUTS))


class MeasureTest(_Split):

    def setUp(self):
        super().setUp()
        # Every probability lies between the previous felt probability and
        # 0.9, so that 0.9 shows every station as unfelt.
        rows = np.flatnonzero(self.split.test)
        quakes, stations = selection.candidates(
            self.data, self.split.test, self.eligible
        )
        self.predicted = runs.Predictions(
            test_rows=rows,
            test_probability=np.full(len(rows), 0.5),
            test_regression=np.full(len(rows), 2.0),
            candidate_quake=quakes,
            candidate_station=stations,
            candidate_probability=np.full(len(quakes), 0.5),
            candidate_regression=np.full(len(quakes), 2.0),
        )
        self.chosen = np.ones(len(self.data.station_number), dtype=np.bool_)

    def _expected(self, values, offset):
        """Measures the summary and the maxima apart from runs.measure."""
        predicted = self.predicted
        rows = predicted.test_rows
        row_quake = self.data.row_quake[rows]
        observed = self.data.observed[rows]
        summary = evaluate.summarize(
            row_quake,
            self.data.felt[rows],
            observed,
            self.data.weight[rows],
            predicted.test_probability,
            predicted.test_regression,
            values,
            offset=offset,
        )
        candidate_display = evaluate.display(
            predicted.candidate_probability,
            predicted.candidate_regression,
            values,
            offset=offset,
        )
        maxima = evaluate.max_per_quake(
            predicted.candidate_quake, candidate_display, row_quake, observed
        )
        return summary, maxima

    def _shown(self, errors):
        """Returns the displayed intensity of each row behind the errors."""
        rows = self.predicted.test_rows
        observed = self.data.observed[rows]
        known = self.data.felt[rows] & ~np.isnan(observed)
        return errors[1] + observed[known]

    def test_measure_uses_the_given_hurdle_values(self):
        unfelt = evaluate.HurdleValues(felt_probability=0.9)

        previous, previous_errors = runs.measure(
            self.data, self.predicted, self.chosen
        )
        measured, errors = runs.measure(
            self.data, self.predicted, self.chosen, unfelt
        )

        np.testing.assert_allclose(self._shown(previous_errors), 2.0, rtol=1e-6)
        np.testing.assert_allclose(self._shown(errors), 0.49, rtol=1e-6)
        summary, maxima = self._expected(unfelt, 0.0)
        self.assertEqual(measured["summary"], summary)
        self.assertEqual(measured["max"], maxima)
        self.assertNotEqual(measured["summary"], previous["summary"])
        self.assertNotEqual(measured["max"], previous["max"])

    def test_measure_applies_the_offset(self):
        measured, errors = runs.measure(
            self.data, self.predicted, self.chosen, offset=0.2
        )

        np.testing.assert_allclose(self._shown(errors), 2.2, rtol=1e-6)
        summary, maxima = self._expected(evaluate.PREVIOUS, 0.2)
        self.assertEqual(measured["summary"], summary)
        self.assertEqual(measured["max"], maxima)


if __name__ == "__main__":
    unittest.main()
