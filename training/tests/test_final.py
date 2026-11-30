# Copyright 2026 oruponu
# SPDX-License-Identifier: MIT
"""Tests the chosen settings and the one evaluation on 2020 to 2024."""

import contextlib
import dataclasses
import io
import json
import pathlib
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np

import shindo_est
from training import arv
from training import evaluate
from training import features
from training import final
from training import hurdle
from training import runs
from training import sources
from training.tests import synthetic

_SETTINGS = dataclasses.replace(final.SETTINGS, max_rounds=20)
# Hurdle values far from the previous ones, so that measuring with the wrong
# values shows.
_HURDLE = evaluate.HurdleValues(0.9, 0.5, 0.49, 3.0)


class ChoiceTest(unittest.TestCase):

    def test_settings_and_hurdle_values_are_the_choice(self):
        self.assertEqual(
            final.SETTINGS,
            hurdle.Settings(max_delta_step=20.0, weighted_regression=True),
        )
        self.assertEqual(
            final.HURDLE, evaluate.HurdleValues(0.35, 0.5, 0.49, 1.4)
        )
        self.assertEqual(
            (final.TRAINING_YEARS, final.TEST_YEARS, final.OFFSETS),
            ((2004, 2019), (2020, 2024), (0.0, 0.2)),
        )


class _Directory(unittest.TestCase):
    """Writes a dataset of 2004 to 2024 with suspicious rows, and an ARV table.

    Every fifth unfelt row is marked suspicious, as the stations of the grid
    stand too far apart for any to be. The settings stop at 20 rounds, and
    the repository counts as clean unless a test says otherwise.
    """

    def setUp(self):
        super().setUp()
        self.revision = mock.patch.object(
            runs, "revision", return_value=("a" * 40, False)
        )
        for patch in (
            self.revision,
            mock.patch.object(final, "SETTINGS", _SETTINGS),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = pathlib.Path(temporary.name)
        data = synthetic.grid_dataset(last_year=2024)
        suspicious = np.zeros_like(data.suspicious)
        suspicious[np.flatnonzero(~data.felt)[::5]] = True
        self.data = dataclasses.replace(data, suspicious=suspicious)
        self.dataset_path = self.directory / "dataset.npz"
        self.data.save(self.dataset_path)
        self.table = synthetic.arv_table()
        self.arv_path = self.directory / "arv.csv"
        arv.write_table(self.arv_path, self.table)
        self.out = self.directory / "out"
        self.evaluation = self.out / "evaluation"

    def _evaluate(self):
        final.evaluate(self.dataset_path, self.arv_path, self.out, threads=2)

    def _results(self):
        return json.loads((self.evaluation / "results.json").read_text())

    def _files(self):
        return {
            path.name: path.read_bytes() for path in self.evaluation.iterdir()
        }


class SplitTest(_Directory):

    def test_evaluation_split(self):
        # One station loses its Cabinet Office ARV.
        number = synthetic.NUMBERS[7]
        self.table[number] = (None, self.table[number][1])
        station = list(self.data.station_number).index(number)

        split = final.evaluation_split(self.data, self.table)

        year = self.data.quake_year[self.data.row_quake]
        held_out = self.data.station_held_out[self.data.row_station]
        self.assertTrue(self.data.suspicious.any())
        self.assertIn(station, self.data.row_station)
        self.assertTrue(held_out[split.test].any())
        # Every quake is 10 km deep, so every suspicious row is left out.
        cabinet = np.array(
            [
                self.table[str(number)][0] is not None
                for number in self.data.station_number
            ]
        )
        kept = cabinet[self.data.row_station] & ~self.data.suspicious
        np.testing.assert_array_equal(
            split.train, kept & ~held_out & (2004 <= year) & (year <= 2019)
        )
        np.testing.assert_array_equal(
            split.test, kept & (2020 <= year) & (year <= 2024)
        )


class EvaluateTest(_Directory):

    def _predicted(self):
        return runs.Predictions.load(self.evaluation / "predictions.npz")

    def test_evaluate_trains_and_predicts_the_split(self):
        with mock.patch.object(hurdle, "fit", wraps=hurdle.fit) as fit:
            self._evaluate()

        split = final.evaluation_split(self.data, self.table)
        self.assertEqual(fit.call_count, 1)
        _, _, row_quake, *_ = fit.call_args.args
        np.testing.assert_array_equal(
            row_quake, self.data.row_quake[split.train]
        )
        predicted = self._predicted()
        np.testing.assert_array_equal(
            predicted.test_rows, np.flatnonzero(split.test)
        )
        (number,) = [
            number for number, (_, jshis) in self.table.items() if jshis is None
        ]
        station = list(self.data.station_number).index(number)
        self.assertIn(station, predicted.candidate_station)

    @mock.patch.object(final, "HURDLE", _HURDLE)
    def test_evaluate_writes_results_for_each_offset(self):
        self._evaluate()

        results = self._results()
        predicted = self._predicted()
        self.assertEqual(list(results["measures"]), ["0.0", "0.2"])
        for offset in final.OFFSETS:
            for group, chosen in runs.groups(self.data).items():
                with self.subTest(offset=offset, group=group):
                    measured, _ = runs.measure(
                        self.data,
                        predicted,
                        chosen,
                        final.HURDLE,
                        offset=offset,
                    )
                    self.assertEqual(
                        results["measures"][str(offset)][group],
                        json.loads(json.dumps(measured)),
                    )
                    previous, _ = runs.measure(
                        self.data,
                        predicted,
                        chosen,
                        evaluate.PREVIOUS,
                        offset=offset,
                    )
                    self.assertNotEqual(measured, previous)
        self.assertEqual(
            results["previous_rmse"], {"all": 0.443, "held_out": 0.504}
        )
        self.assertEqual(results["hurdle"], dataclasses.asdict(final.HURDLE))
        markdown = (self.evaluation / "results.md").read_text()
        self.assertIn("| 0.2 | held_out | ", markdown)

    @mock.patch.object(final, "HURDLE", _HURDLE)
    def test_evaluate_breaks_the_displays_down(self):
        self._evaluate()

        results = self._results()
        predicted = self._predicted()
        rows = predicted.test_rows
        quakes = self.data.row_quake[rows]
        shown = evaluate.display(
            predicted.test_probability,
            predicted.test_regression,
            final.HURDLE,
        )
        epi = runs.distances(
            self.data, self.table, final.CASE, rows, threads=2
        )
        for name, key, edges in (
            ("depth", self.data.quake_depth[quakes], evaluate.DEPTH_EDGES),
            (
                "magnitude",
                self.data.quake_magnitude[quakes],
                evaluate.MAGNITUDE_EDGES,
            ),
            ("distance", epi, evaluate.DISTANCE_EDGES),
        ):
            with self.subTest(breakdown=name):
                expected = evaluate.breakdown(
                    self.data.felt[rows],
                    self.data.observed[rows],
                    shown,
                    key,
                    edges,
                )
                self.assertEqual(
                    results["breakdown"][name],
                    json.loads(json.dumps(expected)),
                )

    def test_evaluate_records_the_inputs(self):
        self._evaluate()

        record = json.loads((self.evaluation / "training.json").read_text())
        inputs = record["inputs"]
        self.assertEqual(inputs["settings"], _SETTINGS.parameters())
        self.assertEqual(inputs["hurdle"], dataclasses.asdict(final.HURDLE))
        self.assertEqual(inputs["head"], "a" * 40)
        self.assertEqual(
            (inputs["dataset"], inputs["arv"]),
            (
                sources.file_sha256(self.dataset_path),
                sources.file_sha256(self.arv_path),
            ),
        )
        self.assertEqual(
            inputs["slabs"],
            [sources.file_sha256(path) for path in features.SLAB_GRIDS],
        )
        self.assertEqual(inputs["shindo_est"], shindo_est.__version__)
        self.assertEqual(
            set(inputs),
            {
                "dataset",
                "arv",
                "slabs",
                "shindo_est",
                "head",
                "settings",
                "hurdle",
            },
        )

    def test_evaluate_resumes_with_the_same_inputs(self):
        self._evaluate()
        record = self.evaluation / "training.json"
        written = record.stat().st_mtime_ns
        (self.evaluation / "results.json").unlink()

        with mock.patch.object(hurdle, "fit", wraps=hurdle.fit) as fit:
            self._evaluate()

        self.assertEqual(fit.call_count, 0)
        self.assertEqual(record.stat().st_mtime_ns, written)
        self.assertTrue((self.evaluation / "results.json").exists())

    def test_evaluate_refuses_other_inputs(self):
        self._evaluate()
        before = self._files()
        changes = {
            "hurdle": mock.patch.object(
                final,
                "HURDLE",
                dataclasses.replace(final.HURDLE, felt_probability=0.3),
            ),
            "settings": mock.patch.object(
                final,
                "SETTINGS",
                dataclasses.replace(_SETTINGS, max_delta_step=10.0),
            ),
            "head": mock.patch.object(
                runs, "revision", return_value=("b" * 40, False)
            ),
        }
        for key, change in changes.items():
            with self.subTest(key=key), change:
                with self.assertRaises(final.FinalRunError) as caught:
                    self._evaluate()
                self.assertIn(key, str(caught.exception))
                self.assertIn("evaluation", str(caught.exception))
                self.assertEqual(self._files(), before)
        table = synthetic.arv_table()
        table[synthetic.NUMBERS[0]] = (2.0, 2.0)
        arv.write_table(self.arv_path, table)
        with self.assertRaisesRegex(final.FinalRunError, "arv"):
            self._evaluate()
        self.assertEqual(self._files(), before)

    def test_evaluate_refuses_a_record_with_missing_files(self):
        self._evaluate()
        (self.evaluation / "classifier.txt").unlink()
        before = self._files()

        with self.assertRaisesRegex(final.FinalRunError, "classifier.txt"):
            self._evaluate()

        self.assertEqual(self._files(), before)

    def test_evaluate_refuses_results_without_a_record(self):
        other = dataclasses.replace(_SETTINGS, max_delta_step=10.0)
        # Each case damages a full evaluation: the files it removes, and
        # whether it leaves the record unreadable.
        cases = {
            "unreadable record": ((), True),
            "missing record": (("training.json",), False),
            "only results.json": (("training.json", "results.md"), False),
            "only results.md": (("training.json", "results.json"), False),
        }
        for case, (removed, unreadable) in cases.items():
            with self.subTest(case=case):
                shutil.rmtree(self.evaluation, ignore_errors=True)
                self._evaluate()
                if unreadable:
                    (self.evaluation / "training.json").write_text("{")
                for name in removed:
                    (self.evaluation / name).unlink()
                before = self._files()

                with (
                    mock.patch.object(final, "SETTINGS", other),
                    mock.patch.object(hurdle, "fit") as fit,
                    self.assertRaisesRegex(final.FinalRunError, "results"),
                ):
                    self._evaluate()

                self.assertEqual(fit.call_count, 0)
                self.assertEqual(self._files(), before)

    def test_evaluate_resumes_a_run_stopped_before_its_record(self):
        # A stop while writing the record leaves the models and the
        # predictions, an unreadable record, and no results.
        self._evaluate()
        (self.evaluation / "results.json").unlink()
        (self.evaluation / "results.md").unlink()
        (self.evaluation / "training.json").write_text("{")

        with mock.patch.object(hurdle, "fit", wraps=hurdle.fit) as fit:
            self._evaluate()

        self.assertEqual(fit.call_count, 1)
        record = json.loads((self.evaluation / "training.json").read_text())
        self.assertEqual(record["inputs"]["settings"], _SETTINGS.parameters())
        self.assertTrue((self.evaluation / "results.json").exists())
        self.assertTrue((self.evaluation / "results.md").exists())

    def test_evaluate_refuses_a_dirty_tree(self):
        with mock.patch.object(runs, "revision", return_value=("a" * 40, True)):
            with self.assertRaisesRegex(final.FinalRunError, "changes"):
                self._evaluate()

        self.assertFalse(self.out.exists())

    def test_evaluate_checks_the_extension(self):
        failing = mock.patch.object(
            features,
            "check_extension",
            side_effect=features.StaleExtensionError("stale"),
        )
        with failing, self.assertRaises(features.StaleExtensionError):
            self._evaluate()

        self.assertFalse(self.out.exists())

    def test_evaluate_compares_the_inputs_before_reading_them(self):
        self._evaluate()
        before = self._files()
        self.arv_path.write_text("not an ARV table", encoding="ascii")

        with self.assertRaisesRegex(final.FinalRunError, "arv"):
            self._evaluate()

        self.assertEqual(self._files(), before)

    def test_evaluate_needs_rows_to_measure(self):
        synthetic.grid_dataset(last_year=2019).save(self.dataset_path)

        with self.assertRaisesRegex(final.FinalRunError, "no rows"):
            self._evaluate()

        self.assertFalse(self.out.exists())


class MainTest(_Directory):

    def _arguments(self):
        return [
            f"--dataset={self.dataset_path}",
            f"--arv={self.arv_path}",
            f"--out={self.out}",
        ]

    def test_main_evaluates(self):
        output = io.StringIO()

        with contextlib.redirect_stdout(output):
            status = final.main(["evaluate", *self._arguments()])

        self.assertEqual(status, 0)
        self.assertEqual(
            output.getvalue(), (self.evaluation / "results.md").read_text()
        )

    def test_main_reports_errors(self):
        with mock.patch.object(
            runs, "revision", return_value=("a" * 40, True)
        ):
            with self.assertLogs(final.__name__, "ERROR"):
                status = final.main(["evaluate", *self._arguments()])

        self.assertEqual(status, 1)


if __name__ == "__main__":
    unittest.main()
