# Copyright 2026 oruponu
# SPDX-License-Identifier: MIT
"""Tests the chosen settings and the one evaluation on 2020 to 2024."""

import contextlib
import dataclasses
import gc
import io
import json
import pathlib
import shutil
import tempfile
import unittest
from unittest import mock
import warnings
import zipfile

import lightgbm
import numpy as np

import shindo_est
from training import arv
from training import evaluate
from training import features
from training import final
from training import hurdle
from training import runs
from training import selection
from training import sources
from training import station_term
from training.tests import synthetic

_SETTINGS = dataclasses.replace(final.SETTINGS, max_rounds=20)
# Hurdle values far from the previous ones, so that measuring with the wrong
# values shows.
_HURDLE = evaluate.HurdleValues(0.9, 0.5, 0.49, 3.0)
# The table of station terms of the station-term fixture.
_FIXTURE_TERMS = {
    "0990003": 0.125,
    "99900": -0.0,
    "9990001": 0.4,
    "9990002": -0.3,
}


def _fixture_slabs():
    return shindo_est.SlabGeometry.read(
        features.FIXTURES / "kuril.csv", features.FIXTURES / "izu_bonin.csv"
    )


class ChoiceTest(unittest.TestCase):

    def test_settings_and_hurdle_values_are_the_choice(self):
        self.assertEqual(
            final.SETTINGS,
            hurdle.Settings(max_delta_step=20.0, weighted_regression=True),
        )
        self.assertEqual(
            final.HURDLE, evaluate.HurdleValues(0.35, 0.5, 0.49, 1.5)
        )
        self.assertEqual(
            (final.TRAINING_YEARS, final.TEST_YEARS, final.OFFSETS),
            ((2004, 2019), (2020, 2024), (0.0, 0.2)),
        )

    def test_no_arv_hurdle_values_are_the_choice(self):
        self.assertEqual(
            final.PROFILES[final.NO_ARV].hurdle,
            evaluate.HurdleValues(0.35, 0.5, 0.49, 1.4),
        )

    def test_station_term_hurdle_values_are_the_choice(self):
        self.assertEqual(
            final.PROFILES[final.STATION_TERM].hurdle,
            evaluate.HurdleValues(0.35, 0.5, 0.49, 1.5),
        )

    def test_station_term_profile(self):
        profile = final.PROFILES[final.STATION_TERM]
        no_arv = final.PROFILES[final.NO_ARV]

        self.assertEqual(profile.name, "station-term")
        self.assertEqual(profile.model_id, "jma-2004-2024-station-term-1")
        self.assertEqual(profile.arv_source, no_arv.arv_source)
        self.assertEqual(
            profile.training_conditions, no_arv.training_conditions
        )
        self.assertEqual(profile.sources, no_arv.sources)
        self.assertTrue(profile.uniform_arv)
        self.assertEqual(
            profile.default_out,
            features.REPOSITORY / "training" / "data" / "final-station-term",
        )
        self.assertIsNone(profile.previous_rmse)
        self.assertTrue(profile.station_term)
        self.assertEqual(profile.compare_with, final.NO_ARV)
        for text in ("35 km", "16 km", "0.2", "2004", "2024", "bulletin"):
            self.assertIn(text, profile.station_term_source)
        for other in (no_arv, final.PROFILES[final.DEFAULT_PROFILE]):
            self.assertFalse(other.station_term)
            self.assertIsNone(other.station_term_source)
            self.assertIsNone(other.compare_with)


class _Directory(unittest.TestCase):
    """A test case with a dataset of 2004 to 2024 and an ARV table on disk.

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
        number = synthetic.NUMBERS[7]
        del self.table[number]
        station = list(self.data.station_number).index(number)

        split = final.evaluation_split(self.data, self.table)

        year = self.data.quake_year[self.data.row_quake]
        held_out = self.data.station_held_out[self.data.row_station]
        self.assertTrue(self.data.suspicious.any())
        self.assertIn(station, self.data.row_station)
        self.assertTrue(held_out[split.test].any())
        # Every quake is 10 km deep, so every suspicious row is left out.
        has_arv = np.array(
            [str(number) in self.table for number in self.data.station_number]
        )
        kept = has_arv[self.data.row_station] & ~self.data.suspicious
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
        candidates = selection.candidates(
            self.data,
            split.test,
            selection.stations_with_arv(self.data, self.table),
        )
        np.testing.assert_array_equal(
            predicted.candidate_station, candidates[1]
        )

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
        epi = runs.distances(self.data, self.table, rows, threads=2)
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

    def test_evaluate_refuses_inputs_only_the_record_has(self):
        self._evaluate()
        path = self.evaluation / runs.RECORD
        record = json.loads(path.read_text())
        record["inputs"]["extra"] = "x"
        path.write_text(json.dumps(record))
        before = self._files()

        with self.assertRaisesRegex(
            final.FinalRunError, r"other inputs \(extra\)"
        ):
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

    def test_evaluate_refuses_another_library_version(self):
        with mock.patch.object(shindo_est, "__version__", "0.1.0"):
            self._evaluate()
        before = self._files()

        with (
            mock.patch.object(shindo_est, "__version__", "0.2.0"),
            self.assertRaisesRegex(
                final.FinalRunError, r"other inputs \(shindo_est\)"
            ),
        ):
            self._evaluate()

        self.assertEqual(self._files(), before)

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


class ManifestTest(unittest.TestCase):

    def test_manifest_is_canonical(self):
        settings = hurdle.Settings(
            max_delta_step=20.0, weighted_regression=True
        )
        with mock.patch.object(final, "SETTINGS", settings):
            text = final.manifest(evaluate.HurdleValues(0.35, 0.5, 0.49, 1.5))

        self.assertEqual(
            text,
            "model_id=jma-2004-2024-cabinet-office-1\n"
            "feature_version=1\n"
            "feature_names=mj depth qlat qlon slat slon log_hypo epi az_sin"
            " az_cos log_arv slab_top updip path_frac\n"
            "hurdle_felt_probability=0.35\n"
            "hurdle_felt_floor=0.5\n"
            "hurdle_unfelt_ceiling=0.49\n"
            "hurdle_logit_per_intensity=1.5\n"
            "arv_source=Cabinet Office seismic intensity increments on a 250 m"
            " mesh (minus one sigma), as ARV = 10^(increment / 1.72) rounded"
            " to 3 decimals, at station positions in whole minutes\n"
            "training_period=Quakes from 2004-01-01 to 2024-12-31 in the JMA"
            " seismic intensity bulletin\n"
            "training_conditions=Quakes with a maximum intensity of 3 or more"
            " and a JMA magnitude; stations in code_p.dat with a Cabinet"
            " Office ARV; unfelt stations beyond max(2 x the farthest felt"
            " distance, 50 km) sampled at 3% with weight 1/0.03; suspicious"
            " unfelt rows of quakes shallower than 150 km left out;"
            " learning_rate=0.05, max_rounds=3000, max_delta_step=20.0,"
            " weighted_regression=True\n"
            "source=Source: Japan Meteorological Agency website"
            " (https://www.data.jma.go.jp/eqev/data/bulletin/shindo_e.html),"
            " edited\n"
            "source=Cabinet Office, study group on the model of earthquakes"
            " directly beneath the Tokyo metropolitan area"
            " (https://www.geospatial.jp/ckan/dataset/1312), edited\n"
            "source=Slab2: Hayes, G., 2018, U.S. Geological Survey data"
            " release, https://doi.org/10.5066/F7PV6JNV\n",
        )
        self.assertEqual(
            final.manifest().splitlines()[3:7],
            [
                "hurdle_felt_probability=0.35",
                "hurdle_felt_floor=0.5",
                "hurdle_unfelt_ceiling=0.49",
                "hurdle_logit_per_intensity=1.5",
            ],
        )

    def test_manifest_refuses_values_without_a_plain_form(self):
        for values in (
            evaluate.HurdleValues(felt_probability=1e-5),
            evaluate.HurdleValues(logit_per_intensity=1e16),
            evaluate.HurdleValues(felt_floor=float("nan")),
        ):
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    final.manifest(values)


class BuildTest(_Directory):

    def _build(self):
        final.build(self.dataset_path, self.arv_path, self.out, threads=2)

    def _build_record(self):
        return json.loads((self.out / "model" / "build.json").read_text())

    def test_build_leaves_out_suspicious_rows(self):
        self._evaluate()
        rows = final.build_rows(self.data, self.table)
        year = self.data.quake_year[self.data.row_quake]
        held_out = self.data.station_held_out[self.data.row_station]
        self.assertTrue(np.any(rows & held_out))
        self.assertTrue(np.any(rows & (year >= 2020)))
        self.assertTrue(np.any(self.data.suspicious))
        self.assertFalse(np.any(rows & self.data.suspicious))

        with mock.patch.object(hurdle, "fit", wraps=hurdle.fit) as fit:
            self._build()

        _, _, row_quake, *_ = fit.call_args.args
        np.testing.assert_array_equal(row_quake, self.data.row_quake[rows])
        self.assertEqual(self._build_record()["rows"], rows.sum())

    def test_build_refits_on_every_row(self):
        self._evaluate()

        with mock.patch.object(hurdle, "refit", wraps=hurdle.refit) as refit:
            self._build()

        record = self._build_record()
        early = record["early_stopping_rounds"]
        rounds = record["refit_rounds"]
        for model in ("classifier", "regressor"):
            with self.subTest(model=model):
                self.assertEqual(rounds[model], round(1.1 * early[model]))
                booster = lightgbm.Booster(
                    model_file=self.out / "model" / f"{model}.txt"
                )
                self.assertEqual(booster.num_trees(), rounds[model])
        rows = final.build_rows(self.data, self.table)
        _, _, felt, observed, weight = refit.call_args.args
        self.assertEqual(len(felt), record["rows"])
        np.testing.assert_array_equal(felt, self.data.felt[rows])
        np.testing.assert_array_equal(observed, self.data.observed[rows])
        np.testing.assert_array_equal(weight, self.data.weight[rows])
        self.assertEqual(
            (self.out / "model" / "manifest.txt").read_bytes(),
            final.manifest().encode("ascii"),
        )

    def test_build_needs_the_evaluated_inputs(self):
        with self.assertRaisesRegex(final.FinalRunError, "evaluat"):
            self._build()
        self._evaluate()
        table = synthetic.arv_table()
        table[synthetic.NUMBERS[0]] = (2.0, 2.0)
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
        }
        for key, change in changes.items():
            with self.subTest(key=key), change:
                with self.assertRaisesRegex(final.FinalRunError, key):
                    self._build()
        arv.write_table(self.arv_path, table)
        with self.assertRaisesRegex(final.FinalRunError, "arv"):
            self._build()
        arv.write_table(self.arv_path, self.table)
        self.assertFalse((self.out / "model").exists())

        other = mock.patch.object(
            runs, "revision", return_value=("b" * 40, False)
        )
        with other, mock.patch.object(hurdle, "fit", wraps=hurdle.fit) as fit:
            self._build()

        self.assertEqual(fit.call_count, 1)
        self.assertEqual(self._build_record()["inputs"]["head"], "b" * 40)

    def test_build_refuses_inputs_only_the_evaluation_has(self):
        self._evaluate()
        path = self.evaluation / runs.RECORD
        record = json.loads(path.read_text())
        record["inputs"]["extra"] = "x"
        path.write_text(json.dumps(record))

        with self.assertRaisesRegex(
            final.FinalRunError, r"other inputs \(extra\)"
        ):
            self._build()

        self.assertFalse((self.out / "model").exists())

    def test_build_accepts_an_evaluation_by_a_verified_version(self):
        with mock.patch.object(shindo_est, "__version__", "0.1.0"):
            self._evaluate()
        before = self._files()

        with mock.patch.object(shindo_est, "__version__", "0.2.0"):
            self._build()

        self.assertEqual(self._build_record()["inputs"]["shindo_est"], "0.2.0")
        self.assertEqual(self._files(), before)

    def test_build_refuses_other_inputs_with_a_verified_version(self):
        with mock.patch.object(shindo_est, "__version__", "0.1.0"):
            self._evaluate()
        before = self._files()
        settings = dataclasses.replace(_SETTINGS, max_delta_step=10.0)

        with (
            mock.patch.object(shindo_est, "__version__", "0.2.0"),
            mock.patch.object(final, "SETTINGS", settings),
            self.assertRaisesRegex(
                final.FinalRunError, r"other inputs \(settings\);"
            ),
        ):
            self._build()

        self.assertEqual(self._files(), before)
        self.assertFalse((self.out / "model").exists())

    def test_build_refuses_an_evaluation_by_an_unverified_version(self):
        self._evaluate()
        path = self.evaluation / runs.RECORD
        record = json.loads(path.read_text())
        for recorded, current in (
            ("0.0.9", "0.2.0"),
            ("0.1.0", "0.3.0"),
            ("0.2.0", "0.1.0"),
        ):
            with self.subTest(recorded=recorded, current=current):
                record["inputs"]["shindo_est"] = recorded
                path.write_text(json.dumps(record))
                before = self._files()

                with (
                    mock.patch.object(shindo_est, "__version__", current),
                    self.assertRaisesRegex(
                        final.FinalRunError, r"other inputs \(shindo_est\)"
                    ),
                ):
                    self._build()

                self.assertEqual(self._files(), before)
                self.assertFalse((self.out / "model").exists())

    def test_build_checks_the_features_before_the_evaluation(self):
        with mock.patch.object(shindo_est, "__version__", "0.1.0"):
            self._evaluate()
        before = self._files()
        failing = mock.patch.object(
            features,
            "check_extension",
            side_effect=features.StaleExtensionError("stale"),
        )

        with (
            mock.patch.object(shindo_est, "__version__", "0.3.0"),
            failing,
            self.assertRaises(features.StaleExtensionError),
        ):
            self._build()

        self.assertEqual(self._files(), before)
        self.assertFalse((self.out / "model").exists())

    def test_build_resumes_with_the_same_inputs(self):
        self._evaluate()
        self._build()

        with mock.patch.object(hurdle, "fit", wraps=hurdle.fit) as fit:
            self._build()
            self.assertEqual(fit.call_count, 0)

            # A rebuild drops the check of the models it replaces.
            (self.out / "model" / "check.json").write_text("{}")
            with mock.patch.object(
                runs, "revision", return_value=("b" * 40, False)
            ):
                self._build()

        self.assertEqual(fit.call_count, 1)
        self.assertFalse((self.out / "model" / "check.json").exists())

    def test_build_needs_a_finished_evaluation(self):
        self._evaluate()
        results = self.evaluation / "results.json"
        damages = (
            ("missing results", results.unlink),
            ("truncated results", lambda: results.write_text('{"settings":')),
        )
        for damage, apply in damages:
            with self.subTest(damage=damage):
                apply()

                with self.assertRaisesRegex(final.FinalRunError, "evaluat"):
                    self._build()

                self.assertFalse((self.out / "model").exists())

    def test_build_rows_need_an_arv(self):
        lost = synthetic.NUMBERS[5]
        kept = synthetic.NUMBERS[6]
        del self.table[lost]

        rows = final.build_rows(self.data, self.table)

        numbers = self.data.station_number[self.data.row_station]
        self.assertFalse(np.any(rows & (numbers == lost)))
        self.assertTrue(np.any(rows & (numbers == kept)))

    def test_build_rows_end_at_2024(self):
        data = synthetic.grid_dataset(last_year=2025)

        rows = final.build_rows(data, self.table)

        year = data.quake_year[data.row_quake]
        self.assertEqual((year[rows].min(), year[rows].max()), (2004, 2024))
        self.assertIn(2025, year)

    def test_build_refuses_a_dirty_tree(self):
        self._evaluate()

        with mock.patch.object(runs, "revision", return_value=("a" * 40, True)):
            with self.assertRaisesRegex(final.FinalRunError, "changes"):
                self._build()

        self.assertFalse((self.out / "model").exists())


def _copy_fixture_models(fixtures, directory):
    """Copies the model file and the model texts of a fixture to directory.

    A fixture's model texts carry only what the packer reads. LightGBM also
    needs label_index and feature_infos in the header, so the copies get
    them and keep the same trees.

    Args:
        fixtures: The directory of the fixture.
        directory: The directory to write to, which must not exist yet.
    """
    directory.mkdir(parents=True)
    shutil.copyfile(fixtures / "model.bin", directory / "model.bin")
    infos = " ".join(["none"] * len(features.FEATURE_NAMES))
    for name in ("classifier.txt", "regressor.txt"):
        text = (fixtures / name).read_text()
        header, trees = text.split("\nTree=0", 1)
        (directory / name).write_text(
            f"{header}label_index=0\nfeature_infos={infos}\n\nTree=0{trees}"
        )


def _write_build_record(directory, dataset_path, arv_path):
    """Writes a build record of the dataset and the ARV table as is."""
    inputs = {
        "dataset": sources.file_sha256(dataset_path),
        "arv": sources.file_sha256(arv_path),
        "slabs": [sources.file_sha256(path) for path in features.SLAB_GRIDS],
    }
    (directory / "build.json").write_text(json.dumps({"inputs": inputs}))


class CheckTest(_Directory):
    """Tests of check on the model file of the fixture and its models."""

    def setUp(self):
        super().setUp()
        self.model = self.out / "model"
        _copy_fixture_models(features.FIXTURES, self.model)
        self._record_build()

    def _record_build(self):
        _write_build_record(self.model, self.dataset_path, self.arv_path)

    def _check(self, values=evaluate.PREVIOUS):
        final.check(
            self.model / "model.bin",
            self.dataset_path,
            self.arv_path,
            self.out,
            threads=2,
            values=values,
            slabs=_fixture_slabs(),
            expected_manifest=(features.FIXTURES / "manifest.txt").read_text(),
        )

    def _check_with_the_default_manifest(self):
        """Runs check without expected_manifest."""
        final.check(
            self.model / "model.bin",
            self.dataset_path,
            self.arv_path,
            self.out,
            threads=2,
            values=evaluate.PREVIOUS,
            slabs=_fixture_slabs(),
        )

    def _shift_first_leaves(self, name, original, shift, leaves=None):
        """Adds shift to leaves of the first tree of a model text.

        Args:
            name: The model text in self.model.
            original: The text to shift.
            shift: The amount added.
            leaves: The indices of the leaves to shift, None for all.
        """
        lines = original.splitlines(keepends=True)
        at = next(
            index
            for index, line in enumerate(lines)
            if line.startswith("leaf_value=")
        )
        values = lines[at].removeprefix("leaf_value=").split()
        shifted = " ".join(
            repr(float(value) + shift)
            if leaves is None or index in leaves
            else value
            for index, value in enumerate(values)
        )
        lines[at] = f"leaf_value={shifted}\n"
        (self.model / name).write_text("".join(lines))

    def _candidates(self):
        """Returns the quakes and the stations of the pairs check compares."""
        split = final.evaluation_split(self.data, self.table)
        return selection.candidates(
            self.data,
            split.test,
            selection.stations_with_arv(self.data, self.table),
        )

    def _pair(self, at):
        """Returns the quake ID and station number of a candidate."""
        quakes, stations = self._candidates()
        return (
            self.data.quake_id[quakes[at]],
            self.data.station_number[stations[at]],
        )

    def test_check_names_the_first_pair_that_differs(self):
        # The classifier's first tree goes left at log_hypo <= 2. Shifting
        # only the leaf that the first candidate does not reach makes a
        # later pair the first to differ.
        quakes, stations = self._candidates()
        values = selection.feature_matrix(
            self.data,
            quakes,
            stations,
            self.table,
            _fixture_slabs(),
            threads=2,
        )
        left = values[:, features.FEATURE_NAMES.index("log_hypo")] <= 2
        first = int(np.argmax(left != left[0]))
        self.assertGreater(first, 0)
        original = (self.model / "classifier.txt").read_text()
        self._shift_first_leaves(
            "classifier.txt", original, 1e-4, leaves=(1 if left[0] else 0,)
        )
        quake, station = self._pair(first)

        with self.assertRaisesRegex(
            ValueError, f"quake {quake} station {station}: "
        ):
            self._check()

    def test_check_accepts_the_same_model(self):
        self._check()

        record = json.loads((self.model / "check.json").read_text())
        split = final.evaluation_split(self.data, self.table)
        quakes, _ = selection.candidates(
            self.data,
            split.test,
            selection.stations_with_arv(self.data, self.table),
        )
        self.assertEqual(record["pairs"], len(quakes))
        self.assertEqual(record["predict_quake"], self._pair(0)[0])
        self.assertLessEqual(record["largest_difference"]["probability"], 1e-6)
        self.assertLessEqual(record["largest_difference"]["regression"], 1e-6)
        self.assertEqual(
            record["model_bytes"], (self.model / "model.bin").stat().st_size
        )
        self.assertGreater(record["predict_milliseconds"], 0)

    def test_check_finds_a_different_model(self):
        # Shifting both leaves of a first tree changes every pair, so the
        # first candidate is named. 0.5 changes the classes; 1e-4 changes
        # only the regression values, or only the probabilities, by more
        # than TOLERANCE.
        quake, station = self._pair(0)
        for name, shift in (
            ("regressor.txt", 0.5),
            ("regressor.txt", 1e-4),
            ("classifier.txt", 1e-4),
        ):
            with self.subTest(name=name, shift=shift):
                original = (self.model / name).read_text()
                self._shift_first_leaves(name, original, shift)
                (self.model / "check.json").write_text("{}")

                with self.assertRaisesRegex(
                    ValueError, f"quake {quake} station {station}: "
                ):
                    self._check()

                self.assertFalse((self.model / "check.json").exists())
                (self.model / name).write_text(original)

    def test_check_needs_candidates(self):
        synthetic.grid_dataset(last_year=2019).save(self.dataset_path)
        self._record_build()

        with self.assertRaisesRegex(ValueError, "no candidates"):
            self._check()

    def test_check_needs_the_built_files(self):
        # A dataset that ends in 2023 would leave 2024 unchecked.
        synthetic.grid_dataset(last_year=2023).save(self.dataset_path)
        with self.assertRaisesRegex(ValueError, "another dataset"):
            self._check()

        self.data.save(self.dataset_path)
        table = synthetic.arv_table()
        table[synthetic.NUMBERS[0]] = (2.0, 2.0)
        arv.write_table(self.arv_path, table)
        with self.assertRaisesRegex(ValueError, "another ARV table"):
            self._check()

        (self.model / "build.json").unlink()
        with self.assertRaises(FileNotFoundError):
            self._check()

    def test_check_needs_the_built_slab_grids(self):
        record = json.loads((self.model / "build.json").read_text())
        record["inputs"]["slabs"] = ["0" * 64] * len(features.SLAB_GRIDS)
        (self.model / "build.json").write_text(json.dumps(record))

        with self.assertRaisesRegex(ValueError, "another set of slab grids"):
            self._check()

    def test_check_keeps_the_last_record_when_refused(self):
        self._check()
        record = (self.model / "check.json").read_bytes()

        def assert_kept(error, pattern, refused):
            with self.assertRaisesRegex(error, pattern):
                refused()
            self.assertEqual((self.model / "check.json").read_bytes(), record)

        # Each case undoes its change, so only one thing is wrong at a time.
        stale = mock.patch.object(
            features,
            "check_extension",
            side_effect=features.StaleExtensionError("stale"),
        )
        with stale:
            assert_kept(features.StaleExtensionError, "stale", self._check)

        model_file = (self.model / "model.bin").read_bytes()
        (self.model / "model.bin").write_bytes(b"not a model file")
        assert_kept(shindo_est.ModelFileError, "not a model", self._check)
        (self.model / "model.bin").write_bytes(model_file)

        assert_kept(
            ValueError, "manifest", self._check_with_the_default_manifest
        )

        regressor = (self.model / "regressor.txt").read_bytes()
        (self.model / "regressor.txt").unlink()
        assert_kept(lightgbm.basic.LightGBMError, "regressor.txt", self._check)
        (self.model / "regressor.txt").write_bytes(regressor)

        table = synthetic.arv_table()
        table[synthetic.NUMBERS[0]] = (2.0, 2.0)
        arv.write_table(self.arv_path, table)
        assert_kept(ValueError, "another ARV table", self._check)

    def test_check_accepts_differences_within_the_tolerance(self):
        # 5e-7 on every regression value stays within TOLERANCE.
        original = (self.model / "regressor.txt").read_text()
        self._shift_first_leaves("regressor.txt", original, 5e-7)

        self._check()

        record = json.loads((self.model / "check.json").read_text())
        self.assertGreater(record["largest_difference"]["regression"], 0)

    def test_check_times_the_stations_in_operation(self):
        self.assertTrue(np.isnat(self.data.station_end).all())
        # The first station's period cannot be read, so both ends are NaT;
        # the second station has no Cabinet Office ARV; and the third
        # closed in 2010.
        nat = np.datetime64("NaT", "m")
        start = self.data.station_start.copy()
        end = self.data.station_end.copy()
        start[0] = end[0] = nat
        end[2] = np.datetime64("2010-01-01T00:00", "m")
        dataclasses.replace(
            self.data, station_start=start, station_end=end
        ).save(self.dataset_path)
        number = str(self.data.station_number[1])
        del self.table[number]
        arv.write_table(self.arv_path, self.table)
        self._record_build()

        self._check()

        record = json.loads((self.model / "check.json").read_text())
        self.assertEqual(
            record["predict_stations"], len(self.data.station_number) - 3
        )

    def test_check_compares_the_classes(self):
        # Other hurdle values change the LightGBM classes only.
        values = evaluate.HurdleValues(0.95, 0.5, 0.49, 1.5)

        with self.assertRaisesRegex(ValueError, "class"):
            self._check(values)

    def test_check_compares_the_manifest(self):
        with self.assertRaisesRegex(ValueError, "manifest"):
            self._check_with_the_default_manifest()

        fixture = (features.FIXTURES / "manifest.txt").read_text()
        with mock.patch.object(
            final, "manifest", return_value=fixture
        ) as built:
            self._check_with_the_default_manifest()

        built.assert_called_once_with(evaluate.PREVIOUS)
        self.assertTrue((self.model / "check.json").exists())

    def test_check_records_the_log_arv_splits(self):
        self._check()

        record = json.loads((self.model / "check.json").read_text())
        self.assertEqual(
            record["arv_splits"], {"classifier": 0, "regressor": 1}
        )

    def test_no_arv_check_refuses_models_that_split_on_log_arv(self):
        self.arv_path = self.directory / "arv-uniform.csv"
        arv.write_table(self.arv_path, dict.fromkeys(self.table, 1.0))
        self._record_build()
        # A record of an earlier check that passed no longer holds.
        (self.model / "check.json").write_text("{}")

        with self.assertRaisesRegex(final.FinalRunError, "log_arv"):
            final.check(
                self.model / "model.bin",
                self.dataset_path,
                self.arv_path,
                self.out,
                threads=2,
                values=evaluate.PREVIOUS,
                slabs=_fixture_slabs(),
                expected_manifest=(
                    features.FIXTURES / "manifest.txt"
                ).read_text(),
                profile=_NO_ARV_CHOSEN,
            )

        self.assertFalse((self.model / "check.json").exists())

    def test_no_arv_check_expects_the_manifest_of_the_profile(self):
        self.arv_path = self.directory / "arv-uniform.csv"
        arv.write_table(self.arv_path, dict.fromkeys(self.table, 1.0))
        self._record_build()
        fixture = (features.FIXTURES / "manifest.txt").read_text()

        with (
            mock.patch.object(final, "manifest", return_value=fixture) as built,
            mock.patch.object(final, "arv_splits", return_value=0),
        ):
            final.check(
                self.model / "model.bin",
                self.dataset_path,
                self.arv_path,
                self.out,
                threads=2,
                values=evaluate.PREVIOUS,
                slabs=_fixture_slabs(),
                profile=_NO_ARV_CHOSEN,
            )

        built.assert_called_once_with(
            evaluate.PREVIOUS, profile=_NO_ARV_CHOSEN
        )

    def test_no_arv_check_uses_the_hurdle_values_of_the_profile(self):
        self.arv_path = self.directory / "arv-uniform.csv"
        arv.write_table(self.arv_path, dict.fromkeys(self.table, 1.0))
        self._record_build()

        with (
            mock.patch.object(final, "manifest", return_value="") as built,
            self.assertRaisesRegex(ValueError, "manifest"),
        ):
            final.check(
                self.model / "model.bin",
                self.dataset_path,
                self.arv_path,
                self.out,
                threads=2,
                slabs=_fixture_slabs(),
                profile=_NO_ARV_CHOSEN,
            )

        built.assert_called_once_with(
            _NO_ARV_CHOSEN.hurdle, profile=_NO_ARV_CHOSEN
        )

    def test_no_arv_check_refuses_a_table_that_is_not_uniform(self):
        # The table is not the one to check with, so an earlier record of
        # the files still holds.
        (self.model / "check.json").write_text("{}")

        with self.assertRaisesRegex(
            final.FinalRunError, "not a uniform ARV table"
        ):
            final.check(
                self.model / "model.bin",
                self.dataset_path,
                self.arv_path,
                self.out,
                threads=2,
                profile=_NO_ARV_CHOSEN,
            )

        self.assertEqual((self.model / "check.json").read_text(), "{}")


class StationTermCheckTest(_Directory):
    """Tests of check on the model file of the station-term fixture.

    The first and the last three stations of the dataset take the numbers of
    the fixture's table of station terms. The first station is not in the ARV
    table, so it is not predicted although it has a term, and the positions of
    the others among those predicted differ from their indices in the dataset.
    """

    def setUp(self):
        super().setUp()
        numbers = self.data.station_number.copy()
        self.term_stations = [0, *range(len(numbers) - 3, len(numbers))]
        numbers[self.term_stations] = list(_FIXTURE_TERMS)
        self.data = dataclasses.replace(self.data, station_number=numbers)
        self.data.save(self.dataset_path)
        self.table = dict.fromkeys(map(str, numbers), 1.0)
        del self.table[str(numbers[0])]
        arv.write_table(self.arv_path, self.table)
        self.fixtures = (
            features.REPOSITORY / "tests" / "fixtures" / "station-term-bundle"
        )
        self.model = self.out / "model"
        _copy_fixture_models(self.fixtures, self.model)
        _write_build_record(self.model, self.dataset_path, self.arv_path)
        self.values = np.zeros(len(numbers))
        self.values[self.term_stations] = list(_FIXTURE_TERMS.values())
        self._save_terms(self.values)

    def _save_terms(self, last_row):
        """Writes station-term.npz with last_row after rows of zeros."""
        values = np.zeros((station_term.FOLDS + 1, len(last_row)))
        values[station_term.FOLDS] = last_row
        weight = np.zeros(len(last_row))
        weight[self.term_stations] = 1.0
        station_term.Terms(
            values=values,
            weight=weight,
            fold=np.full(len(self.data.quake_id), station_term.FOLDS),
        ).save(self.model / "station-term.npz")

    def _check(self):
        final.check(
            self.model / "model.bin",
            self.dataset_path,
            self.arv_path,
            self.out,
            threads=2,
            values=evaluate.PREVIOUS,
            slabs=_fixture_slabs(),
            expected_manifest=(self.fixtures / "manifest.txt").read_text(),
            profile=final.PROFILES[final.STATION_TERM],
        )

    def _candidates(self):
        """Returns the quakes and the stations of the pairs check compares."""
        split = final.evaluation_split(self.data, self.table)
        return selection.candidates(
            self.data,
            split.test,
            selection.stations_with_arv(self.data, self.table),
        )

    def _wrapped_model(self):
        """Returns the model file and a mock that records its calls."""
        model = shindo_est.Model.open(self.model / "model.bin")
        wrapped = mock.Mock(wraps=model)
        wrapped.manifest = model.manifest
        return model, wrapped

    def _given_terms(self, model, call):
        """Looks up the sites of a call of predict.

        Args:
            model: The model file, not the mock that records the calls.
            call: A call of predict that the mock recorded.

        Returns:
            A tuple (given, expected, sites) of the terms the call got, the
            model's terms of its sites, and the numbers of those stations.
        """
        numbers = {
            (float(latitude), float(longitude)): str(number)
            for latitude, longitude, number in zip(
                self.data.station_latitude,
                self.data.station_longitude,
                self.data.station_number,
            )
        }
        sites = [
            numbers[float(latitude), float(longitude)]
            for latitude, longitude in zip(call.args[1], call.args[2])
        ]
        return (
            list(call.kwargs["site_station_term"]),
            [model.station_term(number) for number in sites],
            sites,
        )

    def test_station_term_check_accepts_the_same_model(self):
        _, stations = self._candidates()
        self.assertLessEqual(
            set(self.term_stations[1:]), set(stations.tolist())
        )
        self.assertNotIn(0, stations)

        self._check()

        record = json.loads((self.model / "check.json").read_text())
        self.assertLessEqual(record["largest_difference"]["probability"], 1e-12)
        self.assertLessEqual(record["largest_difference"]["regression"], 1e-12)
        self.assertEqual(
            record["station_term_splits"], {"classifier": 2, "regressor": 2}
        )
        self.assertEqual(record["station_terms"], 3)
        self.assertNotIn("arv_splits", record)

    def test_station_term_check_reads_the_terms_from_the_model(self):
        model, wrapped = self._wrapped_model()

        with mock.patch.object(shindo_est, "Model") as patched:
            patched.open.return_value = wrapped
            self._check()

        calls = wrapped.predict.call_args_list
        # One call for each quake compared, then those of the timing.
        compared = len(np.unique(self._candidates()[0]))
        self.assertGreater(len(calls), compared)
        for call in calls:
            given, expected, _ = self._given_terms(model, call)
            self.assertEqual(given, expected)
        for call in calls[compared:]:
            _, _, sites = self._given_terms(model, call)
            self.assertLessEqual(set(list(_FIXTURE_TERMS)[1:]), set(sites))

    def test_station_term_check_gives_each_side_its_own_terms(self):
        # With the comparison of the terms left out, a table that moves a
        # station across a split shows where each side takes its terms.
        model, wrapped = self._wrapped_model()
        built = self.values.copy()
        built[self.term_stations[-1]] = 0.2
        self._save_terms(built)
        columns = []
        predict = hurdle.Hurdle.predict

        def record(boosters, values):
            columns.append(values[:, station_term.COLUMN].copy())
            return predict(boosters, values)

        with (
            mock.patch.object(shindo_est, "Model") as patched,
            mock.patch.object(final, "_refuse_other_terms"),
            mock.patch.object(hurdle.Hurdle, "predict", record),
            self.assertRaisesRegex(ValueError, "station 9990002: "),
        ):
            patched.open.return_value = wrapped
            self._check()

        _, stations = self._candidates()
        np.testing.assert_array_equal(columns[0], np.float32(built[stations]))
        for call in wrapped.predict.call_args_list:
            given, expected, _ = self._given_terms(model, call)
            self.assertEqual(given, expected)

    def test_station_term_check_finds_another_table(self):
        # The first station is not predicted, and the second has no term in
        # the model file. A change of 1e-9 crosses no split, so the predictions
        # agree.
        last = self.term_stations[-1]
        for stations, packed, built in (
            ([last], -0.3, -0.3 + 1e-9),
            ([0], 0.125, 0.0),
            ([1], 0.0, 1e-9),
            ([1, last], 0.0, 1e-9),
        ):
            with self.subTest(stations=stations):
                other = self.values.copy()
                other[stations] = built
                self._save_terms(other)
                (self.model / "check.json").write_text("{}")

                with self.assertRaises(ValueError) as raised:
                    self._check()

                self.assertEqual(
                    str(raised.exception),
                    f"station {self.data.station_number[stations[0]]}: the"
                    f" model file has the station term {packed};"
                    f" station-term.npz has {built!r}",
                )
                self.assertFalse((self.model / "check.json").exists())

    def test_station_term_check_needs_the_terms(self):
        (self.model / "station-term.npz").unlink()
        (self.model / "check.json").write_text("{}")

        with self.assertRaisesRegex(OSError, "station-term.npz"):
            self._check()

        self.assertEqual((self.model / "check.json").read_text(), "{}")

    def test_station_term_check_needs_the_uniform_table(self):
        table = dict(self.table)
        table["99900"] = 1.5
        arv.write_table(self.arv_path, table)

        with self.assertRaisesRegex(
            final.FinalRunError, "not a uniform ARV table"
        ):
            self._check()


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

    def test_main_prints_the_build_and_check_records(self):
        model = self.out / "model"
        model.mkdir(parents=True)
        files = (self.dataset_path, self.arv_path, self.out)
        cases = (
            ("build", [], "build.json", files),
            (
                "check",
                ["--model=model.bin"],
                "check.json",
                (pathlib.Path("model.bin"), *files),
            ),
        )
        for command, options, name, forwarded in cases:
            with self.subTest(command=command):
                (model / name).write_text(f'{{"{command}": true}}\n')
                output = io.StringIO()

                with (
                    mock.patch.object(final, command) as run,
                    contextlib.redirect_stdout(output),
                ):
                    status = final.main(
                        [command, *options, *self._arguments()]
                    )

                self.assertEqual(status, 0)
                run.assert_called_once_with(*forwarded)
                self.assertEqual(output.getvalue(), (model / name).read_text())

    def test_main_reports_lightgbm_errors(self):
        failing = mock.patch.object(
            final, "check", side_effect=lightgbm.basic.LightGBMError("none")
        )
        arguments = ["check", "--model=model.bin", *self._arguments()]

        with failing, self.assertLogs(final.__name__, "ERROR"):
            status = final.main(arguments)

        self.assertEqual(status, 1)

    def test_main_reports_errors(self):
        with mock.patch.object(
            runs, "revision", return_value=("a" * 40, True)
        ):
            with self.assertLogs(final.__name__, "ERROR"):
                status = final.main(["evaluate", *self._arguments()])

        self.assertEqual(status, 1)

    def test_main_passes_the_profile(self):
        self.evaluation.mkdir(parents=True)
        (self.evaluation / "results.md").write_text("# no-arv\n")
        output = io.StringIO()

        with (
            mock.patch.object(final, "evaluate") as run,
            contextlib.redirect_stdout(output),
        ):
            status = final.main(
                ["evaluate", "--profile=no-arv", *self._arguments()]
            )

        self.assertEqual(status, 0)
        run.assert_called_once_with(
            self.dataset_path,
            self.arv_path,
            self.out,
            profile=final.PROFILES[final.NO_ARV],
        )

    def test_main_passes_the_comparison(self):
        self.evaluation.mkdir(parents=True)
        (self.evaluation / "results.md").write_text("# station-term\n")
        data = features.REPOSITORY / "training" / "data"
        arguments = ["evaluate", "--profile=station-term", *self._arguments()]

        with (
            mock.patch.object(final, "evaluate") as run,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            final.main(arguments)
            final.main([*arguments, "--compare=other"])

        profile = final.PROFILES[final.STATION_TERM]
        first, second = run.call_args_list
        self.assertEqual(
            first.args, (self.dataset_path, self.arv_path, self.out)
        )
        self.assertEqual(
            first.kwargs,
            {
                "profile": profile,
                "compare_directory": data / "final-no-arv" / "evaluation",
            },
        )
        self.assertEqual(
            second.kwargs["compare_directory"], pathlib.Path("other")
        )

    def test_profile_defaults(self):
        data = features.REPOSITORY / "training" / "data"
        for options, out, table in (
            ([], data / "final", data / "arv.csv"),
            (["--profile=cabinet-office"], data / "final", data / "arv.csv"),
            (
                ["--profile=no-arv"],
                data / "final-no-arv",
                data / "arv-uniform.csv",
            ),
        ):
            with self.subTest(options=options):
                arguments = final.parse_arguments(["build", *options])

                self.assertEqual((arguments.out, arguments.arv), (out, table))

        arguments = final.parse_arguments(
            ["build", "--profile=no-arv", *self._arguments()]
        )
        self.assertEqual(
            (arguments.out, arguments.arv), (self.out, self.arv_path)
        )


# The no-ARV profile with hurdle values other than those of the default
# profile, so that using the default values shows.
_NO_ARV_CHOSEN = dataclasses.replace(
    final.PROFILES[final.NO_ARV],
    hurdle=evaluate.HurdleValues(0.4, 0.5, 0.49, 2.0),
)
_NO_ARV_UNCHOSEN = dataclasses.replace(
    final.PROFILES[final.NO_ARV], hurdle=None
)


class ProfileTest(unittest.TestCase):

    def test_the_default_profile_is_the_present_model(self):
        profile = final.PROFILES[final.DEFAULT_PROFILE]

        self.assertEqual(final.DEFAULT_PROFILE, final.CABINET_OFFICE)
        self.assertEqual(profile.model_id, final.MODEL_ID)
        self.assertEqual(profile.hurdle, final.HURDLE)
        self.assertEqual(profile.default_out, final.DEFAULT_OUT)
        self.assertEqual(profile.previous_rmse, final.PREVIOUS_RMSE)
        self.assertFalse(profile.uniform_arv)

    def test_the_no_arv_profile(self):
        profile = final.PROFILES[final.NO_ARV]

        self.assertEqual(profile.name, "no-arv")
        self.assertEqual(profile.model_id, "jma-2004-2024-no-arv-1")
        self.assertTrue(profile.uniform_arv)
        self.assertEqual(profile.default_out.name, "final-no-arv")
        self.assertIsNone(profile.previous_rmse)
        self.assertTrue(profile.arv_source.startswith("none ("))
        self.assertNotIn("Cabinet Office", " ".join(profile.sources))
        self.assertNotIn("Cabinet Office", profile.training_conditions)

    def test_no_arv_manifest(self):
        text = final.manifest(profile=_NO_ARV_CHOSEN)

        lines = text.splitlines()
        self.assertEqual(lines[0], "model_id=jma-2004-2024-no-arv-1")
        self.assertEqual(
            lines[3:7],
            [
                "hurdle_felt_probability=0.4",
                "hurdle_felt_floor=0.5",
                "hurdle_unfelt_ceiling=0.49",
                "hurdle_logit_per_intensity=2.0",
            ],
        )
        self.assertIn(
            "arv_source=none (every site's ARV was 1.0 in training; the"
            " models do not use log_arv)\n",
            text,
        )
        self.assertIn(
            "training_conditions=Quakes with a maximum intensity of 3 or more"
            " and a JMA magnitude; stations in code_p.dat inside the"
            " first-order meshes; unfelt stations beyond",
            text,
        )
        self.assertNotIn("Cabinet Office", text)
        self.assertEqual(
            [line for line in lines if line.startswith("source=")],
            [
                "source=Source: Japan Meteorological Agency website"
                " (https://www.data.jma.go.jp/eqev/data/bulletin/shindo_e"
                ".html), edited",
                "source=Slab2: Hayes, G., 2018, U.S. Geological Survey data"
                " release, https://doi.org/10.5066/F7PV6JNV",
            ],
        )

    def test_no_arv_manifest_needs_chosen_hurdle_values(self):
        with self.assertRaisesRegex(final.FinalRunError, "not chosen yet"):
            final.manifest(profile=_NO_ARV_UNCHOSEN)

    def test_station_term_manifest(self):
        text = final.manifest(profile=final.PROFILES[final.STATION_TERM])

        lines = [line.split("=", 1) for line in text.splitlines()]
        self.assertEqual(
            [key for key, _ in lines],
            [
                "model_id",
                "feature_version",
                "feature_names",
                "hurdle_felt_probability",
                "hurdle_felt_floor",
                "hurdle_unfelt_ceiling",
                "hurdle_logit_per_intensity",
                "arv_source",
                "station_term_source",
                "training_period",
                "training_conditions",
                "source",
                "source",
            ],
        )
        values = dict(lines)
        self.assertEqual(values["feature_version"], "2")
        self.assertEqual(values["feature_names"].split()[10], "station_term")
        self.assertTrue(values["arv_source"].startswith("none"))
        for part in ("35 km", "16 km", "2004 to 2024", "bulletin"):
            self.assertIn(part, values["station_term_source"])

    def test_parse_arguments_station_term(self):
        data = features.REPOSITORY / "training" / "data"

        arguments = final.parse_arguments(
            ["evaluate", "--profile=station-term"]
        )

        self.assertEqual(
            (arguments.arv, arguments.out, arguments.compare),
            (
                data / "arv-uniform.csv",
                data / "final-station-term",
                data / "final-no-arv" / "evaluation",
            ),
        )
        arguments = final.parse_arguments(
            ["evaluate", "--profile=station-term", "--compare=other"]
        )
        self.assertEqual(arguments.compare, pathlib.Path("other"))
        for options in ([], ["--profile=no-arv"]):
            self.assertIsNone(
                final.parse_arguments(["evaluate", *options]).compare
            )
        for options in (["build"], ["check", "--model=model.bin"]):
            with self.subTest(command=options[0]):
                with (
                    contextlib.redirect_stderr(io.StringIO()) as stderr,
                    self.assertRaises(SystemExit),
                ):
                    final.parse_arguments([*options, "--compare=other"])
                self.assertIn("--compare=other", stderr.getvalue())


class NoArvTest(_Directory):
    """Tests of the no-ARV profile on the dataset with an ARV of 1.0."""

    def setUp(self):
        super().setUp()
        self.uniform_path = self.directory / "arv-uniform.csv"
        arv.write_table(self.uniform_path, dict.fromkeys(self.table, 1.0))

    def _run(self, command, arv_path=None, profile=_NO_ARV_CHOSEN):
        command(
            self.dataset_path,
            self.uniform_path if arv_path is None else arv_path,
            self.out,
            threads=2,
            profile=profile,
        )

    def test_no_arv_refuses_a_table_that_is_not_uniform(self):
        for command in (final.evaluate, final.build):
            with self.subTest(command=command.__name__):
                with self.assertRaisesRegex(
                    final.FinalRunError, "not a uniform ARV table"
                ):
                    self._run(command, self.arv_path)

                self.assertFalse(self.out.exists())

    def test_no_arv_refuses_unchosen_hurdle_values(self):
        for command in (final.evaluate, final.build):
            with self.subTest(command=command.__name__):
                with self.assertRaisesRegex(
                    final.FinalRunError, "not chosen yet"
                ):
                    self._run(command, profile=_NO_ARV_UNCHOSEN)

                self.assertFalse(self.out.exists())

    def test_no_arv_models_never_split_on_log_arv(self):
        self._run(final.evaluate)
        self._run(final.build)

        model = self.out / "model"
        for name in ("classifier.txt", "regressor.txt"):
            booster = lightgbm.Booster(model_file=model / name)
            self.assertEqual(final.arv_splits(booster), 0)
        self.assertEqual(
            (model / "manifest.txt").read_text(),
            final.manifest(profile=_NO_ARV_CHOSEN),
        )

    def test_no_arv_build_keeps_the_records_when_refused(self):
        self._run(final.evaluate)
        model = self.out / "model"
        model.mkdir()
        for name in ("build.json", "check.json"):
            (model / name).write_text(f'{{"{name}": true}}\n')

        with (
            mock.patch.object(final, "arv_splits", return_value=1),
            self.assertRaisesRegex(final.FinalRunError, "log_arv"),
        ):
            self._run(final.build)

        for name in ("build.json", "check.json"):
            self.assertEqual(
                (model / name).read_text(), f'{{"{name}": true}}\n'
            )

    def test_no_arv_build_refuses_built_models_that_split_on_log_arv(self):
        self._run(final.evaluate)
        self._run(final.build)

        with (
            mock.patch.object(final, "_train") as train,
            mock.patch.object(final, "arv_splits", return_value=1),
            self.assertRaisesRegex(final.FinalRunError, "log_arv"),
        ):
            self._run(final.build)

        train.assert_not_called()

    def test_no_arv_build_refuses_models_that_split_on_log_arv(self):
        self._run(final.evaluate)

        with (
            mock.patch.object(final, "arv_splits", return_value=1),
            self.assertRaisesRegex(final.FinalRunError, "log_arv"),
        ):
            self._run(final.build)

        self.assertFalse((self.out / "model").exists())

    def test_default_profile_records_no_profile_key(self):
        self._evaluate()

        record = json.loads((self.evaluation / "training.json").read_text())
        self.assertNotIn("profile", record["inputs"])

    def test_no_arv_records_its_profile(self):
        self._run(final.evaluate)

        record = json.loads((self.evaluation / "training.json").read_text())
        self.assertEqual(record["inputs"]["profile"], "no-arv")
        self.assertEqual(
            record["inputs"]["hurdle"],
            dataclasses.asdict(_NO_ARV_CHOSEN.hurdle),
        )

    def test_results_name_the_model(self):
        self._evaluate()

        self.assertEqual(self._results()["model_id"], final.MODEL_ID)
        markdown = (self.evaluation / "results.md").read_text()
        self.assertIn(final.MODEL_ID, markdown)
        self.assertIn("## Previous model", markdown)

    def test_no_arv_results_leave_out_the_previous_model(self):
        self._run(final.evaluate)

        results = self._results()
        self.assertEqual(results["model_id"], "jma-2004-2024-no-arv-1")
        self.assertNotIn("previous_rmse", results)
        markdown = (self.evaluation / "results.md").read_text()
        self.assertIn("jma-2004-2024-no-arv-1", markdown)
        self.assertNotIn("## Previous model", markdown)


def _table(markdown, title):
    """Returns the rows of the table under a heading, by column label."""
    lines = markdown.splitlines()
    start = lines.index(f"## {title}") + 2
    header = [cell.strip() for cell in lines[start].strip("|").split("|")]
    rows = []
    for line in lines[start + 2 :]:
        if not line:
            break
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        rows.append(dict(zip(header, cells, strict=True)))
    return rows


class StationTermTest(_Directory):
    """Tests of the station-term profile against a finished no-ARV one.

    Both profiles take the hurdle values of this module and the dataset with
    an ARV of 1.0. The no-ARV evaluation is in out/no-arv.
    """

    def setUp(self):
        super().setUp()
        self.uniform_path = self.directory / "arv-uniform.csv"
        arv.write_table(self.uniform_path, dict.fromkeys(self.table, 1.0))
        patch = mock.patch.dict(
            final.PROFILES,
            {
                final.NO_ARV: dataclasses.replace(
                    final.PROFILES[final.NO_ARV],
                    hurdle=_NO_ARV_CHOSEN.hurdle,
                ),
                final.STATION_TERM: dataclasses.replace(
                    final.PROFILES[final.STATION_TERM], hurdle=_HURDLE
                ),
            },
        )
        patch.start()
        self.addCleanup(patch.stop)
        self.no_arv = self.out / "no-arv"
        self.compare = self.no_arv / "evaluation"
        self._no_arv(self.dataset_path, self.no_arv)

    def _no_arv(self, dataset_path, out):
        final.evaluate(
            dataset_path,
            self.uniform_path,
            out,
            threads=2,
            profile=final.PROFILES[final.NO_ARV],
        )

    def _station_term(
        self, dataset_path=None, out=None, compare=None, **options
    ):
        final.evaluate(
            self.dataset_path if dataset_path is None else dataset_path,
            self.uniform_path,
            self.out if out is None else out,
            threads=2,
            profile=final.PROFILES[final.STATION_TERM],
            compare_directory=self.compare if compare is None else compare,
            **options,
        )

    def _build(self, dataset_path=None, out=None):
        final.build(
            self.dataset_path if dataset_path is None else dataset_path,
            self.uniform_path,
            self.out if out is None else out,
            threads=2,
            profile=final.PROFILES[final.STATION_TERM],
        )

    def _build_rows(self, data=None):
        table = dict.fromkeys(self.table, 1.0)
        data = self.data if data is None else data
        return np.flatnonzero(final.build_rows(data, table))

    def _with_unused_records(self):
        """Leaves a quake and a station without records for the terms.

        Their rows become felt rows without an instrumental intensity, which
        the models train on and station_term.fit does not use.

        Returns:
            A tuple (data, station) of the dataset and the station.
        """
        station = 0
        lost = (self.data.row_quake == 0) | (self.data.row_station == station)
        data = dataclasses.replace(
            self.data,
            felt=self.data.felt | lost,
            observed=np.where(lost, np.nan, self.data.observed).astype(
                np.float32
            ),
        )
        return data, station

    def _split(self):
        return final.evaluation_split(
            self.data, dict.fromkeys(self.table, 1.0)
        )

    def _in_two_regions(self):
        """Moves two evaluated quakes to Hokkaido and a training one to Tohoku.

        Tohoku then has no evaluated quake.

        Returns:
            A tuple (data, moved) of the dataset and the quakes moved to
            Hokkaido.
        """
        moved = np.flatnonzero(self.data.quake_year >= 2022)[:2]
        region = self.data.quake_region.astype("<U8")
        region[moved] = "hokkaido"
        region[np.flatnonzero(self.data.quake_year < 2020)[0]] = "tohoku"
        return dataclasses.replace(self.data, quake_region=region), moved

    def _evaluate_both(self, data):
        """Evaluates both profiles on another dataset.

        Returns:
            A tuple (evaluation, compare) of the directories of the
            station-term and the no-ARV evaluation.
        """
        path = self.directory / "other.npz"
        data.save(path)
        out, other_out = self.out / "other", self.out / "other-no-arv"
        compare = other_out / "evaluation"
        self._no_arv(path, other_out)
        self._station_term(dataset_path=path, out=out, compare=compare)
        return out / "evaluation", compare

    def _expected_pair(self, data, evaluation, compare, chosen):
        """Compares the saved predictions on the chosen test rows.

        Args:
            data: The dataset.
            evaluation: The directory of the station-term evaluation.
            compare: The directory of the no-ARV evaluation.
            chosen: Whether each test row is compared, a boolean array.

        Returns:
            The comparison as the results should hold it.
        """
        predicted = runs.Predictions.load(evaluation / "predictions.npz")
        other = runs.Predictions.load(compare / "predictions.npz")
        rows = predicted.test_rows[chosen]
        paired = evaluate.paired_comparison(
            data.row_quake[rows],
            data.felt[rows],
            data.observed[rows],
            data.weight[rows],
            evaluate.display(
                predicted.test_probability, predicted.test_regression, _HURDLE
            )[chosen],
            evaluate.display(
                other.test_probability,
                other.test_regression,
                _NO_ARV_CHOSEN.hurdle,
            )[chosen],
        )
        expected = dataclasses.asdict(paired)
        expected["top_quake"] = str(data.quake_id[paired.top_quake])
        return json.loads(json.dumps(expected))

    def _refused(self, pattern):
        """Runs the evaluation, which must refuse before it changes a file."""
        existed = self.evaluation.exists()
        before = self._digests()
        with (
            mock.patch.object(runs.Trainer, "train") as train,
            self.assertRaisesRegex(final.FinalRunError, pattern),
        ):
            self._station_term()

        train.assert_not_called()
        self.assertEqual(self.evaluation.exists(), existed)
        self.assertEqual(self._digests(), before)

    def _assert_refuses_damaged_predictions(self, cases):
        """Checks that the evaluation refuses each damaged comparison.

        Args:
            cases: By name, a function that takes the path of the predictions
                to compare with and damages the file. The file is put back
                after each.
        """
        path = self.compare / "predictions.npz"
        original = path.read_bytes()
        for name, damage in cases.items():
            with self.subTest(damage=name):
                damage(path)

                # np.load leaves a file it cannot read as a zip open.
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", ResourceWarning)
                    self._refused("predictions")
                    gc.collect()

                path.write_bytes(original)

    def _digests(self):
        """Returns the SHA-256 of every file of the test, by path."""
        return {
            str(path.relative_to(self.directory)): sources.file_sha256(path)
            for path in self.directory.rglob("*")
            if path.is_file()
        }

    def _assert_shown(self, row, label, values):
        """Checks every cell of a row of results.md against the JSON.

        Args:
            row: The cells of the row, by column label.
            label: The label of the column that names the row.
            values: The values of the JSON by key. A column without one
                should show "-".
        """
        self.assertLessEqual(
            {"felt_rmse", "other_ets", "felt_rmse_low", "ets_high", "wins"},
            set(row),
        )
        for column, cell in row.items():
            if column == label:
                continue
            measure, _, end = column.rpartition("_")
            if end in ("low", "high"):
                value = values.get(f"{measure}_interval")
                if value is not None:
                    value = value[("low", "high").index(end)]
            else:
                value = values.get(column)
            if value is None:
                expected = "-"
            elif isinstance(value, float):
                expected = f"{value:.3f}"
            else:
                expected = str(value)
            self.assertEqual(cell, expected, (row[label], column))

    def test_evaluate_fits_the_terms_on_the_training_rows(self):
        with mock.patch.object(
            station_term, "fit", wraps=station_term.fit
        ) as fit:
            self._station_term()

        fit.assert_called_once()
        rows = fit.call_args.args[1]
        train = np.flatnonzero(self._split().train)
        validation = hurdle.validation_quakes(self.data.row_quake[train])
        self.assertTrue(validation.any())
        self.assertTrue(np.isin(rows, train).all())
        self.assertFalse(np.isin(rows, train[validation]).any())
        np.testing.assert_array_equal(rows, train[~validation])
        years = self.data.quake_year[self.data.row_quake[rows]]
        self.assertLess(years.max(), 2020)
        self.assertTrue((self.evaluation / "station-term.npz").exists())

    def test_evaluate_passes_the_option_to_the_trainer(self):
        with mock.patch.object(
            runs, "complete", wraps=runs.complete
        ) as complete:
            self._station_term()

        self.assertEqual(complete.call_args.kwargs, {"station_term": True})
        self.assertTrue((self.evaluation / "station-term.npz").exists())

    def test_evaluate_refuses_to_train_over_lost_terms(self):
        self._station_term()
        (self.evaluation / "station-term.npz").unlink()
        before = self._files()

        with (
            mock.patch.object(runs.Trainer, "train") as train,
            self.assertRaisesRegex(final.FinalRunError, "station-term.npz"),
        ):
            self._station_term()

        train.assert_not_called()
        self.assertEqual(self._files(), before)

    def test_evaluate_reports_again_from_the_same_inputs(self):
        self._station_term()
        before = self._files()
        for name in ("results.json", "results.md"):
            (self.evaluation / name).unlink()

        with mock.patch.object(runs.Trainer, "train") as train:
            self._station_term()

        train.assert_not_called()
        self.assertEqual(self._files(), before)

    def test_evaluate_refuses_a_missing_comparison(self):
        for name in (None, "training.json", "results.json"):
            with self.subTest(missing=name):
                backup = self.directory / "backup"
                shutil.copytree(self.compare, backup)
                if name is None:
                    shutil.rmtree(self.compare)
                else:
                    (self.compare / name).unlink()

                self._refused("no-arv")

                shutil.rmtree(self.compare, ignore_errors=True)
                shutil.move(backup, self.compare)

    def test_evaluate_refuses_a_broken_comparison(self):
        for name, text in (
            ("training.json", '{"settings":'),
            ("training.json", "[]"),
            ("training.json", '{"inputs": null}'),
            ("results.json", '{"settings":'),
        ):
            with self.subTest(name=name, text=text):
                path = self.compare / name
                original = path.read_text()
                path.write_text(text)

                self._refused("no-arv")

                path.write_text(original)

    def test_evaluate_compares_across_commits_and_settings(self):
        settings = dataclasses.replace(_SETTINGS, max_rounds=19)
        for name, patch in (
            (
                "commit",
                mock.patch.object(
                    runs, "revision", return_value=("b" * 40, False)
                ),
            ),
            ("settings", mock.patch.object(final, "SETTINGS", settings)),
        ):
            with self.subTest(changed=name), patch:
                out = self.out / name

                self._station_term(out=out)

                results = json.loads(
                    (out / "evaluation" / "results.json").read_text()
                )
                self.assertEqual(results["comparison"]["with"], "no-arv")

    def test_evaluate_refuses_unreadable_comparison_predictions(self):
        path = self.compare / "predictions.npz"
        original = path.read_bytes()
        shifted = runs.Predictions.load(path)

        def drop_a_row(target):
            dataclasses.replace(
                shifted,
                test_rows=shifted.test_rows[1:],
                test_probability=shifted.test_probability[1:],
                test_regression=shifted.test_regression[1:],
            ).save(target)

        def reverse_the_stations(target):
            dataclasses.replace(
                shifted, candidate_station=shifted.candidate_station[::-1]
            ).save(target)

        def save_an_array(target):
            with target.open("wb") as file:
                np.save(file, shifted.test_rows)

        def leave_out_an_array(target):
            arrays = dataclasses.asdict(shifted)
            del arrays["test_regression"]
            np.savez(target, **arrays)

        def break_an_array(target):
            leave_out_an_array(target)
            with zipfile.ZipFile(target, "a") as file:
                file.writestr("test_regression.npy", b"not an array")

        self._assert_refuses_damaged_predictions(
            {
                "missing": lambda target: target.unlink(),
                "garbage": lambda target: target.write_bytes(b"not an npz"),
                "truncated": lambda target: target.write_bytes(original[:200]),
                "other test rows": drop_a_row,
                "other candidates": reverse_the_stations,
                "an array": save_an_array,
                "no test_regression": leave_out_an_array,
                "broken test_regression": break_an_array,
            }
        )

    def test_evaluate_refuses_bad_values_in_comparison_predictions(self):
        predicted = runs.Predictions.load(self.compare / "predictions.npz")

        def change(name, values):
            changed = dataclasses.replace(predicted, **{name: values})
            return changed.save

        cases = {}
        for name in ("test_probability", "test_regression"):
            values = getattr(predicted, name)
            cases[f"short {name}"] = change(name, values[1:])
            cases[f"long {name}"] = change(name, np.append(values, 0.5))
            cases[f"two-dimensional {name}"] = change(name, values[:, None])
            for number in (np.nan, np.inf, -np.inf):
                not_finite = values.copy()
                not_finite[-1] = number
                cases[f"{number} in {name}"] = change(name, not_finite)
            for kind in ("f4", "i8", "U32", "datetime64[s]"):
                cases[f"{kind} {name}"] = change(
                    name, np.zeros(len(values), np.int64).astype(kind)
                )
        self._assert_refuses_damaged_predictions(cases)

    def test_evaluate_refuses_a_comparison_from_other_inputs(self):
        path = self.compare / "training.json"
        original = path.read_text()
        record = json.loads(original)
        hurdle_values = record["inputs"]["hurdle"]
        changes = [
            ("dataset", "0" * 64),
            ("arv", "0" * 64),
            ("profile", "cabinet-office"),
        ]
        for name, value in hurdle_values.items():
            changes.append(("hurdle", {**hurdle_values, name: value + 0.1}))
        for key, value in changes:
            with self.subTest(key=key, value=value):
                changed = json.loads(original)
                changed["inputs"][key] = value
                path.write_text(json.dumps(changed))

                self._refused(rf"other inputs \({key}\)")

                path.write_text(original)

        with self.subTest(key="no profile"):
            del record["inputs"]["profile"]
            path.write_text(json.dumps(record))

            self._refused(r"other inputs \(profile\)")

    def test_evaluate_refuses_a_comparison_with_other_hurdle_values(self):
        profiles = {
            final.NO_ARV: dataclasses.replace(
                final.PROFILES[final.NO_ARV], hurdle=_HURDLE
            )
        }
        with mock.patch.dict(final.PROFILES, profiles):
            self._refused("hurdle")

    def test_evaluate_checks_the_comparison_when_it_reports_again(self):
        self._station_term()
        path = self.compare / "training.json"
        original = path.read_text()
        record = json.loads(original)
        record["inputs"]["hurdle"]["felt_floor"] = 0.6

        with self.subTest(changed="hurdle"):
            path.write_text(json.dumps(record))

            self._refused(r"other inputs \(hurdle\)")

            path.write_text(original)

        self._assert_refuses_damaged_predictions(
            {"garbage": lambda target: target.write_bytes(b"not an npz")}
        )

        with self.subTest(missing="results.json"):
            (self.compare / "results.json").unlink()

            self._refused("no-arv")

    def test_evaluate_needs_the_comparison_only_for_its_profile(self):
        for profile in (
            final.PROFILES[final.NO_ARV],
            final.PROFILES[final.DEFAULT_PROFILE],
        ):
            with self.subTest(profile=profile.name):
                out = self.directory / f"refused-{profile.name}"

                with self.assertRaisesRegex(final.FinalRunError, "compare"):
                    final.evaluate(
                        self.dataset_path,
                        self.uniform_path,
                        out,
                        threads=2,
                        profile=profile,
                        compare_directory=self.compare,
                    )

                self.assertFalse(out.exists())

    def test_evaluate_uses_the_default_comparison(self):
        no_arv = final.PROFILES[final.NO_ARV]
        with mock.patch.dict(
            final.PROFILES,
            {
                final.NO_ARV: dataclasses.replace(
                    no_arv, default_out=self.no_arv
                )
            },
        ):
            final.evaluate(
                self.dataset_path,
                self.uniform_path,
                self.out,
                threads=2,
                profile=final.PROFILES[final.STATION_TERM],
            )

        self.assertEqual(self._results()["comparison"]["with"], "no-arv")

    def test_results_compare_with_no_arv(self):
        self._station_term()

        results = self._results()
        other = json.loads((self.compare / "results.json").read_text())
        comparison = results["comparison"]
        self.assertEqual(comparison["with"], "no-arv")
        self.assertEqual(comparison["model_id"], "jma-2004-2024-no-arv-1")
        self.assertEqual(
            comparison["hurdle"], dataclasses.asdict(_NO_ARV_CHOSEN.hurdle)
        )
        self.assertEqual(results["hurdle"], dataclasses.asdict(_HURDLE))
        self.assertEqual(list(comparison["groups"]), list(runs.GROUPS))
        measures = results["measures"]["0.0"]["all"]["summary"]
        other_measures = other["measures"]["0.0"]["all"]["summary"]
        everyone = comparison["groups"]["all"]
        self.assertAlmostEqual(everyone["felt_rmse"], measures["felt_rmse"])
        self.assertAlmostEqual(
            everyone["other_felt_rmse"], other_measures["felt_rmse"]
        )
        self.assertNotAlmostEqual(
            everyone["felt_rmse"], everyone["other_felt_rmse"]
        )
        row_station = self.data.row_station[self._split().test]
        for group, stations in runs.groups(self.data).items():
            paired = comparison["groups"][group]
            expected = self._expected_pair(
                self.data,
                self.evaluation,
                self.compare,
                stations[row_station],
            )
            self.assertEqual(paired, expected, group)
            summary = results["measures"]["0.0"][group]["summary"]
            other_summary = other["measures"]["0.0"][group]["summary"]
            self.assertEqual(paired["felt_rows"], summary["felt_rows"], group)
            self.assertAlmostEqual(paired["felt_rmse"], summary["felt_rmse"])
            self.assertAlmostEqual(
                paired["other_felt_rmse"], other_summary["felt_rmse"]
            )
        self.assertEqual(everyone["samples"], 3000)
        self.assertEqual(everyone["felt_rows"], measures["felt_rows"])
        markdown = (self.evaluation / "results.md").read_text()
        rows = _table(markdown, "Compared with no-arv")
        self.assertEqual([row["Stations"] for row in rows], list(runs.GROUPS))
        rmse, other_rmse = measures["felt_rmse"], other_measures["felt_rmse"]
        self.assertEqual(rows[2]["felt_rmse"], f"{rmse:.3f}")
        self.assertEqual(rows[2]["other_felt_rmse"], f"{other_rmse:.3f}")
        for row in rows:
            paired = comparison["groups"][row["Stations"]]
            self._assert_shown(row, "Stations", paired)
        self.assertIn("## Regions", markdown)

    def test_results_compare_each_region(self):
        data, _ = self._in_two_regions()

        evaluation, compare = self._evaluate_both(data)

        results = json.loads((evaluation / "results.json").read_text())
        regions = results["comparison"]["regions"]
        self.assertEqual(list(regions), ["hokkaido", "kanto"])
        predicted = runs.Predictions.load(evaluation / "predictions.npz")
        other = runs.Predictions.load(compare / "predictions.npz")
        rows = predicted.test_rows
        row_region = data.quake_region[data.row_quake[rows]]
        for name, region in regions.items():
            chosen = row_region == name
            paired = self._expected_pair(data, evaluation, compare, chosen)
            self.assertGreater(region["felt_rows"], 0, name)
            self.assertEqual(region["paired"], paired, name)
            for key in ("quakes", "felt_rows"):
                self.assertEqual(region[key], paired[key], (name, key))
            for key in ("felt_rmse", "other_felt_rmse", "ets", "other_ets"):
                self.assertAlmostEqual(region[key], paired[key], msg=key)
            felt, weight = data.felt[rows], data.weight[rows]
            for key, model, values in (
                ("frequency_bias", predicted, _HURDLE),
                ("other_frequency_bias", other, _NO_ARV_CHOSEN.hurdle),
            ):
                shown = evaluate.display(
                    model.test_probability, model.test_regression, values
                )
                self.assertAlmostEqual(
                    region[key],
                    evaluate.frequency_bias(
                        felt[chosen], shown[chosen], weight[chosen]
                    ),
                    msg=key,
                )
        table = _table((evaluation / "results.md").read_text(), "Regions")
        self.assertEqual([row["Region"] for row in table], list(regions))
        for row in table:
            region = regions[row["Region"]]
            self._assert_shown(row, "Region", {**region["paired"], **region})

    def test_results_record_the_quakes_of_the_terms(self):
        with mock.patch.object(
            station_term, "fit", wraps=station_term.fit
        ) as fit:
            self._station_term()

        rows = fit.call_args.args[1]
        train = np.flatnonzero(self._split().train)
        quakes = self.data.row_quake
        years = self.data.quake_year[quakes[rows]]
        terms = station_term.Terms.load(
            self.evaluation / "station-term.npz"
        )
        section = self._results()["station_term"]
        self.assertEqual(
            section,
            {
                "rows": len(rows),
                "quakes": len(np.unique(quakes[rows])),
                "first_year": int(years.min()),
                "last_year": int(years.max()),
                "stations": int((terms.weight > 0).sum()),
                "validation_quakes": (
                    len(np.unique(quakes[train]))
                    - len(np.unique(quakes[rows]))
                ),
                "excluded": "validation quakes of the training rows",
            },
        )
        self.assertGreater(section["validation_quakes"], 0)
        self.assertGreater(section["stations"], 0)

    def test_results_survive_a_region_without_felt_rows(self):
        data, moved = self._in_two_regions()
        in_moved = np.isin(data.row_quake, moved)
        data = dataclasses.replace(
            data,
            felt=data.felt & ~in_moved,
            observed=np.where(in_moved, np.nan, data.observed).astype(
                np.float32
            ),
        )

        evaluation, _ = self._evaluate_both(data)

        results = json.loads((evaluation / "results.json").read_text())
        regions = results["comparison"]["regions"]
        self.assertEqual(set(regions), {"hokkaido", "kanto"})
        empty = regions["hokkaido"]
        self.assertEqual(empty["felt_rows"], 0)
        self.assertEqual(empty["quakes"], len(moved))
        for key in (
            "felt_rmse",
            "other_felt_rmse",
            "frequency_bias",
            "other_frequency_bias",
            "paired",
        ):
            self.assertIsNone(empty[key], key)
        self.assertIsNotNone(regions["kanto"]["paired"])
        table = _table((evaluation / "results.md").read_text(), "Regions")
        row = next(row for row in table if row["Region"] == "hokkaido")
        self._assert_shown(row, "Region", empty)

    def test_results_survive_a_group_without_intensities(self):
        held_out = runs.groups(self.data)["held_out"][self.data.row_station]
        data = dataclasses.replace(
            self.data,
            observed=np.where(held_out, np.nan, self.data.observed).astype(
                np.float32
            ),
        )

        evaluation, _ = self._evaluate_both(data)

        results = json.loads((evaluation / "results.json").read_text())
        groups = results["comparison"]["groups"]
        empty = [group for group, paired in groups.items() if paired is None]
        self.assertEqual(empty, ["held_out"])
        rows = _table(
            (evaluation / "results.md").read_text(), "Compared with no-arv"
        )
        self.assertEqual([row["Stations"] for row in rows], list(runs.GROUPS))
        for row in rows:
            paired = groups[row["Stations"]]
            shown = {} if paired is None else paired
            self._assert_shown(row, "Stations", shown)

    def test_results_survive_an_undefined_ets(self):
        real = evaluate.paired_comparison

        def undefined(*arguments, **keywords):
            paired = real(*arguments, **keywords)
            if paired is None:
                return None
            return dataclasses.replace(
                paired,
                ets=None,
                other_ets=None,
                ets_difference=None,
                ets_interval=None,
                undefined_ets=paired.samples,
            )

        with mock.patch.object(
            evaluate, "paired_comparison", side_effect=undefined
        ):
            self._station_term()

        comparison = self._results()["comparison"]
        everyone = comparison["groups"]["all"]
        for key in (
            "ets",
            "other_ets",
            "ets_difference",
            "ets_interval",
        ):
            self.assertIsNone(everyone[key], key)
        self.assertEqual(everyone["undefined_ets"], 3000)
        markdown = (self.evaluation / "results.md").read_text()
        rows = _table(markdown, "Compared with no-arv")
        row = rows[2]
        self.assertEqual(row["Stations"], "all")
        for column in ("ets", "other_ets", "ets_difference", "ets_low"):
            self.assertEqual(row[column], "-", column)
        self.assertNotEqual(row["felt_rmse"], "-")

    def test_station_term_build_fits_terms_twice(self):
        self._station_term()

        with (
            mock.patch.object(
                station_term, "fit", wraps=station_term.fit
            ) as fit,
            mock.patch.object(
                selection, "feature_matrix", wraps=selection.feature_matrix
            ) as feature_matrix,
        ):
            self._build()

        feature_matrix.assert_called_once()
        rows = self._build_rows()
        early_rows = runs.term_rows(self.data, rows)
        self.assertLess(len(early_rows), len(rows))
        self.assertEqual(fit.call_count, 2)
        first, second = (call.args[1] for call in fit.call_args_list)
        np.testing.assert_array_equal(first, early_rows)
        np.testing.assert_array_equal(second, rows)

    def test_station_term_build_trains_on_terms_without_the_quake(self):
        data, _ = self._with_unused_records()
        evaluation, _ = self._evaluate_both(data)
        given = {}

        def copying(name, train):
            # The caller changes the matrix in place between the two calls.
            def copy(values, names, *arguments, **keywords):
                given[name] = (values.copy(), names)
                return train(values, names, *arguments, **keywords)

            return copy

        with (
            mock.patch.object(
                hurdle, "fit", side_effect=copying("fit", hurdle.fit)
            ),
            mock.patch.object(
                hurdle, "refit", side_effect=copying("refit", hurdle.refit)
            ),
        ):
            self._build(self.directory / "other.npz", evaluation.parent)

        rows = self._build_rows(data)
        quakes = data.row_quake[rows]
        stations = data.row_station[rows]
        early_terms = station_term.fit(data, runs.term_rows(data, rows))
        full_terms = station_term.fit(data, rows)
        matrix = selection.feature_matrix(
            data,
            quakes,
            stations,
            dict.fromkeys(self.table, 1.0),
            features.read_slabs(),
            threads=2,
        )
        columns = {}
        for name, terms in (("fit", early_terms), ("refit", full_terms)):
            with self.subTest(model=name):
                values, names = given[name]
                columns[name] = values[:, station_term.COLUMN]
                matrix[:, station_term.COLUMN] = np.float32(
                    terms.of(quakes, stations)
                )
                self.assertEqual(names, station_term.FEATURE_NAMES)
                np.testing.assert_array_equal(values, matrix, strict=True)
        self.assertTrue(np.any(columns["fit"] != columns["refit"]))
        validation = hurdle.validation_quakes(quakes)
        self.assertTrue(validation.any())
        np.testing.assert_array_equal(
            columns["fit"][validation],
            np.float32(
                early_terms.values[station_term.FOLDS, stations[validation]]
            ),
        )
        # A quake outside the folds reads the term computed from all of them,
        # so none of its rows may be among those the term is computed from.
        outside = full_terms.fold[quakes] == station_term.FOLDS
        self.assertTrue(outside.any())
        used = (data.weight[rows] == 1) & (
            ~data.felt[rows] | np.isfinite(data.observed[rows])
        )
        self.assertFalse(np.any(outside & used))

    def test_station_term_build_writes_its_table(self):
        data, station = self._with_unused_records()
        evaluation, _ = self._evaluate_both(data)

        self._build(self.directory / "other.npz", evaluation.parent)

        model = evaluation.parent / "model"
        rows = self._build_rows(data)
        self.assertIn(station, data.row_station[rows])
        expected = station_term.fit(data, rows)
        self.assertEqual(expected.weight[station], 0)
        terms = station_term.Terms.load(model / "station-term.npz")
        for name in ("values", "weight", "fold"):
            with self.subTest(array=name):
                np.testing.assert_array_equal(
                    getattr(terms, name),
                    getattr(expected, name),
                    strict=True,
                )
        path = self.directory / "expected.csv"
        station_term.write_table(path, data, expected)
        self.assertEqual(
            (model / "station_terms.csv").read_bytes(), path.read_bytes()
        )
        table = expected.values[station_term.FOLDS][expected.weight > 0]
        record = json.loads((model / "build.json").read_text())
        self.assertEqual(
            record["station_term"],
            {
                "stations": int((expected.weight > 0).sum()),
                "minimum": float(table.min()),
                "maximum": float(table.max()),
            },
        )
        self.assertEqual(
            (model / "manifest.txt").read_bytes(),
            final.manifest(
                profile=final.PROFILES[final.STATION_TERM]
            ).encode("ascii"),
        )

    def test_station_term_build_resumes_only_with_its_table(self):
        self._station_term()
        self._build()
        model = self.out / "model"

        with mock.patch.object(hurdle, "fit", wraps=hurdle.fit) as fit:
            self._build()
            self.assertEqual(fit.call_count, 0)
            names = ("station_terms.csv", "station-term.npz")
            for count, name in enumerate(names, start=1):
                with self.subTest(missing=name):
                    (model / name).unlink()

                    self._build()

                    self.assertEqual(fit.call_count, count)
                    self.assertTrue((model / name).exists())

    def test_station_term_build_recovers_from_a_stop(self):
        self._station_term()
        self._build()
        model = self.out / "model"
        table = model / "station_terms.csv"
        written = table.read_bytes()
        for owner, name in (
            (lightgbm.Booster, "save_model"),
            (station_term.Terms, "save"),
            (station_term, "write_table"),
        ):
            with self.subTest(stopped_in=name):
                (model / "station-term.npz").unlink()
                table.write_bytes(b"stale\n")

                with (
                    mock.patch.object(
                        owner, name, side_effect=OSError("stopped")
                    ),
                    self.assertRaisesRegex(OSError, "stopped"),
                ):
                    self._build()

                self.assertEqual(table.read_bytes(), b"stale\n")
                self.assertFalse((model / "build.json").exists())

                with mock.patch.object(hurdle, "fit", wraps=hurdle.fit) as fit:
                    self._build()

                fit.assert_called_once()
                self.assertEqual(table.read_bytes(), written)
                self.assertTrue((model / "station-term.npz").exists())
                self.assertTrue((model / "build.json").exists())

    def test_station_term_build_allows_splits_on_its_column(self):
        self._station_term()

        with mock.patch.object(final, "arv_splits", return_value=1):
            self._build()
            # The models built already are not refused either.
            self._build()

        self.assertTrue((self.out / "model" / "build.json").exists())

    def test_other_profiles_keep_their_inputs_and_results(self):
        final.evaluate(
            self.dataset_path, self.arv_path, self.out / "default", threads=2
        )
        self._station_term()

        inputs = {
            "dataset",
            "arv",
            "slabs",
            "shindo_est",
            "head",
            "settings",
            "hurdle",
        }
        measured = {
            "model_id",
            "settings",
            "hurdle",
            "trees",
            "train_rows",
            "test_rows",
            "measures",
            "breakdown",
        }
        for out, input_keys, result_keys in (
            (self.out / "default", inputs, measured | {"previous_rmse"}),
            (self.no_arv, inputs | {"profile"}, measured),
            (
                self.out,
                inputs | {"profile"},
                measured | {"station_term", "comparison"},
            ),
        ):
            with self.subTest(out=out.name):
                evaluation = out / "evaluation"
                record = json.loads((evaluation / "training.json").read_text())
                results = json.loads((evaluation / "results.json").read_text())

                self.assertEqual(set(record["inputs"]), input_keys)
                self.assertEqual(set(results), result_keys)
        record = json.loads((self.evaluation / "training.json").read_text())
        self.assertEqual(record["inputs"]["profile"], "station-term")


if __name__ == "__main__":
    unittest.main()
