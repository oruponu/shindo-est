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
from training.tests import synthetic

_SETTINGS = dataclasses.replace(final.SETTINGS, max_rounds=20)
# Hurdle values far from the previous ones, so that measuring with the wrong
# values shows.
_HURDLE = evaluate.HurdleValues(0.9, 0.5, 0.49, 3.0)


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


class CheckTest(_Directory):
    """Tests of check on the model file of the fixture and its models.

    The fixture's model texts carry only what the packer reads. LightGBM
    also needs label_index and feature_infos in the header, so the copies
    get them and keep the same trees.
    """

    def setUp(self):
        super().setUp()
        self.model = self.out / "model"
        self.model.mkdir(parents=True)
        shutil.copyfile(
            features.FIXTURES / "model.bin", self.model / "model.bin"
        )
        infos = " ".join(["none"] * len(features.FEATURE_NAMES))
        for name in ("classifier.txt", "regressor.txt"):
            text = (features.FIXTURES / name).read_text()
            header, trees = text.split("\nTree=0", 1)
            (self.model / name).write_text(
                f"{header}label_index=0\nfeature_infos={infos}\n\nTree=0{trees}"
            )
        self._record_build()

    def _record_build(self):
        """Writes a build record of the dataset and the ARV table as is."""
        inputs = {
            "dataset": sources.file_sha256(self.dataset_path),
            "arv": sources.file_sha256(self.arv_path),
            "slabs": [
                sources.file_sha256(path) for path in features.SLAB_GRIDS
            ],
        }
        (self.model / "build.json").write_text(json.dumps({"inputs": inputs}))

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


if __name__ == "__main__":
    unittest.main()
