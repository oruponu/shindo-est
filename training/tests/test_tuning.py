# Copyright 2026 oruponu
# SPDX-License-Identifier: MIT
"""Tests training and measuring the settings to choose from."""

import contextlib
import dataclasses
import hashlib
import io
import json
import pathlib
import tempfile
import unittest
from unittest import mock

import numpy as np

from training import arv
from training import evaluate
from training import features
from training import hurdle
from training import runs
from training import selection
from training import sources
from training import station_term
from training import tuning
from training.tests import synthetic

_ROUNDS = 20
_VARIANTS = {
    tuning.BASELINE: hurdle.Settings(max_rounds=_ROUNDS),
    tuning.REFERENCE: hurdle.Settings(max_rounds=_ROUNDS, max_delta_step=20.0),
}


class VariantsTest(unittest.TestCase):

    def test_variants(self):
        settings = {
            name: (
                variant.max_delta_step,
                variant.max_rounds,
                variant.weighted_regression,
            )
            for name, variant in tuning.VARIANTS.items()
        }

        self.assertEqual(
            settings,
            {
                "baseline": (0.0, 3000, False),
                "guard": (20.0, 3000, False),
                "guard-long": (20.0, 10000, False),
                "guard-weighted": (20.0, 3000, True),
                "guard-long-weighted": (20.0, 10000, True),
                "long": (0.0, 10000, False),
                "weighted": (0.0, 3000, True),
                "long-weighted": (0.0, 10000, True),
            },
        )
        self.assertEqual(
            {variant.learning_rate for variant in tuning.VARIANTS.values()},
            {hurdle.Settings().learning_rate},
        )
        self.assertEqual(
            tuning.DEFAULT_VARIANTS,
            (
                "baseline",
                "guard",
                "guard-long",
                "guard-weighted",
                "guard-long-weighted",
            ),
        )


class _Directory(unittest.TestCase):
    """Writes a dataset with suspicious rows and an ARV table.

    The stations of the grid stand too far apart for any unfelt row to be
    suspicious, so every fifth unfelt row is marked. The variants are two
    short ones, and the repository counts as changed unless a test says
    otherwise.
    """

    def setUp(self):
        super().setUp()
        for patch in (
            mock.patch.object(runs, "revision", return_value=("a" * 40, True)),
            mock.patch.object(tuning, "VARIANTS", _VARIANTS),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = pathlib.Path(temporary.name)
        data = synthetic.grid_dataset()
        suspicious = np.zeros_like(data.suspicious)
        suspicious[np.flatnonzero(~data.felt)[::5]] = True
        self.data = dataclasses.replace(data, suspicious=suspicious)
        self.dataset_path = self.directory / "dataset.npz"
        self.data.save(self.dataset_path)
        self.table = synthetic.arv_table()
        self.arv_path = self.directory / "arv.csv"
        arv.write_table(self.arv_path, self.table)
        self.out = self.directory / "out"

    def _run(self, variants=tuple(_VARIANTS), term=False):
        tuning.run(
            self.dataset_path,
            self.arv_path,
            self.out,
            variants=variants,
            threads=2,
            station_term=term,
        )

    def _report(self, term=False):
        tuning.report(
            self.out,
            self.dataset_path,
            self.arv_path,
            threads=2,
            station_term=term,
        )
        return json.loads((self.out / "results.json").read_text())

    def _saved(self, name):
        with np.load(self.out / name / "predictions.npz") as arrays:
            return {key: arrays[key] for key in arrays.files}

    def _record(self, name):
        return json.loads((self.out / name / "training.json").read_text())

    def _rewrite_probabilities(self, make):
        """Replaces the test probabilities of each variant.

        Args:
            make: Returns the new probabilities given their number.
        """
        for name in _VARIANTS:
            saved = self._saved(name)
            saved["test_probability"] = make(len(saved["test_rows"]))
            np.savez(self.out / name / "predictions.npz", **saved)

    def _spread(self):
        """Spreads the test probabilities of each variant over 0.2 to 0.4.

        Twenty rounds leave every probability near the share of felt rows,
        which gives no bin of the logit slopes two shares between 0 and 1.
        Spread, the bins below 0.40 have a slope and the others none.
        """
        rng = np.random.default_rng(5)
        self._rewrite_probabilities(lambda size: rng.uniform(0.2, 0.4, size))

    def _year(self):
        allowed = selection.rows(self.data, self.table)
        return selection.splits(self.data, allowed)[0]


class RunTest(_Directory):

    def test_tuning_never_sees_quakes_after_2019(self):
        self.assertIn(2020, self.data.quake_year)

        with mock.patch.object(hurdle, "fit", wraps=hurdle.fit) as fit:
            self._run()

        self.assertEqual(fit.call_count, len(_VARIANTS))
        for call in fit.call_args_list:
            _, _, row_quake, *_ = call.args
            trained = self.data.quake_year[row_quake]
            self.assertEqual((trained.min(), trained.max()), (2004, 2016))
        for name in _VARIANTS:
            saved = self._saved(name)
            for part, quakes in (
                ("test rows", self.data.row_quake[saved["test_rows"]]),
                ("candidates", saved["candidate_quake"]),
            ):
                with self.subTest(name=name, part=part):
                    predicted = self.data.quake_year[quakes]
                    self.assertEqual(
                        (predicted.min(), predicted.max()), (2017, 2019)
                    )

    def test_tuning_leaves_out_suspicious_rows(self):
        quake_year = self.data.quake_year[self.data.row_quake]
        for years in ((2004, 2016), (2017, 2019)):
            inside = (years[0] <= quake_year) & (quake_year <= years[1])
            self.assertTrue(np.any(self.data.suspicious & inside))

        self._run()

        year = self._year()
        self.assertFalse(np.any(self.data.suspicious & year.train))
        for name in _VARIANTS:
            with self.subTest(name=name):
                record = self._record(name)
                self.assertEqual(record["train_rows"], year.train.sum())
                self.assertEqual(record["test_rows"], year.test.sum())
                test_rows = self._saved(name)["test_rows"]
                self.assertFalse(self.data.suspicious[test_rows].any())

    def test_tuning_leaves_out_a_station_without_an_arv(self):
        number = synthetic.NUMBERS[7]
        del self.table[number]
        arv.write_table(self.arv_path, self.table)
        station = list(self.data.station_number).index(number)
        self.assertIn(station, self.data.row_station)

        self._run(variants=(tuning.REFERENCE,))

        saved = self._saved(tuning.REFERENCE)
        self.assertNotIn(station, self.data.row_station[saved["test_rows"]])
        self.assertNotIn(station, saved["candidate_station"])

    def test_run_records_the_inputs_of_each_variant(self):
        train = np.flatnonzero(self._year().train).astype("<i8")
        digest = hashlib.sha256(train.tobytes()).hexdigest()

        self._run()

        for name, settings in _VARIANTS.items():
            with self.subTest(name=name):
                inputs = self._record(name)["inputs"]
                self.assertEqual(
                    (inputs["variant"], inputs["split"]), (name, "year")
                )
                self.assertEqual(inputs["parameters"], settings.parameters())
                self.assertEqual(inputs["train_rows_sha256"], digest)
                self.assertEqual(
                    inputs["slabs"],
                    [sources.file_sha256(path) for path in features.SLAB_GRIDS],
                )

    def test_run_without_station_term_keeps_the_inputs(self):
        self._run(variants=(tuning.REFERENCE,))

        inputs = self._record(tuning.REFERENCE)["inputs"]
        self.assertEqual(
            set(inputs),
            {
                "dataset",
                "arv",
                "slabs",
                "shindo_est",
                "head",
                "dirty",
                "split",
                "train_rows_sha256",
                "variant",
                "parameters",
            },
        )
        terms = self.out / tuning.REFERENCE / runs.STATION_TERMS
        self.assertFalse(terms.exists())

    def test_run_with_station_term_trains_on_it(self):
        with mock.patch.object(hurdle, "fit", wraps=hurdle.fit) as fit:
            self._run(term=True)

        self.assertEqual(fit.call_count, len(_VARIANTS))
        for call in fit.call_args_list:
            self.assertEqual(tuple(call.args[1]), station_term.FEATURE_NAMES)
        for name in _VARIANTS:
            with self.subTest(name=name):
                inputs = self._record(name)["inputs"]
                self.assertIs(inputs["station_term"], True)
                terms = self.out / name / runs.STATION_TERMS
                self.assertTrue(terms.exists())

    def test_run_with_station_term_resumes(self):
        terms = self.out / tuning.REFERENCE / runs.STATION_TERMS
        clean = mock.patch.object(
            runs, "revision", return_value=("a" * 40, False)
        )
        with clean, mock.patch.object(hurdle, "fit", wraps=hurdle.fit) as fit:
            for step, term, trained in (
                ("without the term", False, 1),
                ("with the term", True, 2),
                ("with the term again", True, 2),
                ("the terms are lost", True, 3),
                ("without the term again", False, 4),
            ):
                with self.subTest(step=step):
                    if step == "the terms are lost":
                        terms.unlink()

                    self._run(variants=(tuning.REFERENCE,), term=term)

                    self.assertEqual(fit.call_count, trained)
                    self.assertEqual(terms.exists(), term)

    def test_run_resumes_and_retrains_changed_settings(self):
        changed = {
            **_VARIANTS,
            tuning.REFERENCE: hurdle.Settings(
                max_rounds=_ROUNDS, max_delta_step=10.0
            ),
        }
        clean = mock.patch.object(
            runs, "revision", return_value=("a" * 40, False)
        )
        with clean, mock.patch.object(hurdle, "fit", wraps=hurdle.fit) as fit:
            self._run()
            self._run()
            self.assertEqual(fit.call_count, 2)

            with mock.patch.object(tuning, "VARIANTS", changed):
                self._run()

            self.assertEqual(fit.call_count, 3)
            self.assertEqual(
                fit.call_args.kwargs["settings"], changed[tuning.REFERENCE]
            )

        with mock.patch.object(hurdle, "fit", wraps=hurdle.fit) as fit:
            self._run()
            self._run()
            self.assertEqual(fit.call_count, 4)

    def test_run_retrains_on_other_inputs(self):
        clean = mock.patch.object(
            runs, "revision", return_value=("a" * 40, False)
        )
        with clean, mock.patch.object(hurdle, "fit", wraps=hurdle.fit) as fit:
            self._run()
            (self.out / tuning.BASELINE / "regressor.txt").unlink()
            self._run()
            self.assertEqual(fit.call_count, 3)
            self.assertEqual(
                fit.call_args.kwargs["settings"], _VARIANTS[tuning.BASELINE]
            )

            table = synthetic.arv_table()
            table[synthetic.NUMBERS[0]] = 2.0
            arv.write_table(self.arv_path, table)
            self._run()
            self.assertEqual(fit.call_count, 5)

            observed = self.data.observed.copy()
            observed[np.flatnonzero(~np.isnan(observed))[0]] += 0.1
            dataclasses.replace(self.data, observed=observed).save(
                self.dataset_path
            )
            self._run()
            self.assertEqual(fit.call_count, 7)

        other = mock.patch.object(
            runs, "revision", return_value=("b" * 40, False)
        )
        with other, mock.patch.object(hurdle, "fit", wraps=hurdle.fit) as fit:
            self._run()
            self.assertEqual(fit.call_count, 2)

    def test_run_trains_a_repeated_variant_once(self):
        with mock.patch.object(hurdle, "fit", wraps=hurdle.fit) as fit:
            self._run(variants=(tuning.REFERENCE, tuning.REFERENCE))

        self.assertEqual(fit.call_count, 1)

    def test_run_refuses_unknown_variants(self):
        with self.assertRaisesRegex(ValueError, "'other'"):
            self._run(variants=("other",))

        self.assertFalse(self.out.exists())

    def test_run_checks_the_extension(self):
        failing = mock.patch.object(
            features,
            "check_extension",
            side_effect=features.StaleExtensionError("stale"),
        )
        with failing, self.assertRaises(features.StaleExtensionError):
            self._run()

        self.assertFalse(self.out.exists())


class ReportTest(_Directory):

    def setUp(self):
        super().setUp()
        self._run()
        self._spread()

    def _rewrite_input(self, key, value):
        """Changes one input in the record of REFERENCE."""
        path = self.out / tuning.REFERENCE / "training.json"
        record = json.loads(path.read_text())
        record["inputs"][key] = value
        path.write_text(json.dumps(record))

    def test_report_chooses_threshold_and_slope(self):
        year = self._year()
        rows = np.flatnonzero(year.test)
        self.assertTrue(
            self.data.station_held_out[self.data.row_station[rows]].any()
        )
        values = selection.feature_matrix(
            self.data,
            self.data.row_quake[rows],
            self.data.row_station[rows],
            self.table,
            features.read_slabs(),
            threads=2,
        )
        epi = values[:, features.FEATURE_NAMES.index("epi")].astype(np.float64)
        felt = self.data.felt[rows]
        weight = self.data.weight[rows]

        results = self._report()

        for name in _VARIANTS:
            with self.subTest(name=name):
                probability = self._saved(name)["test_probability"]
                sweep = evaluate.sweep_thresholds(
                    felt, weight, probability, epi
                )
                slopes = evaluate.logit_slopes(
                    felt, self.data.observed[rows], weight, probability
                )
                self.assertEqual(
                    [part.slope is None for part in slopes],
                    [False, False, False, True, True],
                )
                expected = {
                    "threshold": evaluate.choose_threshold(sweep),
                    "logit_slope": evaluate.choose_logit_slope(slopes),
                    "sweep": [dataclasses.asdict(score) for score in sweep],
                    "slopes": [dataclasses.asdict(part) for part in slopes],
                }
                self.assertEqual(
                    results["variants"][name]["hurdle"],
                    json.loads(json.dumps(expected)),
                )

    def _errors(self):
        """Measures each variant on each group apart from report.

        Returns:
            A tuple (measured, errors) of the measures and the Errors of each
            variant by group.
        """
        measured = {name: {} for name in _VARIANTS}
        errors = {name: {} for name in _VARIANTS}
        for name in _VARIANTS:
            predicted = runs.Predictions.load(
                self.out / name / "predictions.npz"
            )
            for group, chosen in runs.groups(self.data).items():
                measured[name][group], errors[name][group] = runs.measure(
                    self.data, predicted, chosen
                )
        return measured, errors

    def test_report_measures_each_group(self):
        results = self._report()

        measured, _ = self._errors()
        for name in _VARIANTS:
            for group in runs.GROUPS:
                with self.subTest(name=name, group=group):
                    self.assertEqual(
                        results["variants"][name]["groups"][group],
                        json.loads(json.dumps(measured[name][group])),
                    )

    def test_report_compares_with_the_reference(self):
        results = self._report()

        measured, errors = self._errors()
        name = f"{tuning.BASELINE} - {tuning.REFERENCE}"
        for group in runs.GROUPS:
            with self.subTest(group=group):
                difference = results["differences"][group]
                self.assertEqual(list(difference), [name])
                self.assertNotAlmostEqual(
                    difference[name]["rmse"]["difference"], 0.0
                )
                self.assertNotAlmostEqual(difference[name]["ets"], 0.0)
                expected = runs.difference(
                    errors[tuning.BASELINE][group],
                    errors[tuning.REFERENCE][group],
                )
                self.assertEqual(
                    difference[name]["rmse"], json.loads(json.dumps(expected))
                )
                self.assertAlmostEqual(
                    difference[name]["ets"],
                    measured[tuning.BASELINE][group]["summary"]["ets"]
                    - measured[tuning.REFERENCE][group]["summary"]["ets"],
                )

    def test_report_writes_the_differences_table(self):
        results = self._report()

        name = f"{tuning.BASELINE} - {tuning.REFERENCE}"
        compared = results["differences"]["all"][name]
        cells = [compared["rmse"][key] for key in runs.INTERVAL]
        row = " | ".join(f"{value:.3f}" for value in [*cells, compared["ets"]])
        markdown = (self.out / "results.md").read_text()
        self.assertIn(
            "| Comparison | Stations | RMSE difference | 2.5% | 97.5%"
            " | ETS difference |\n|---|---|---|---|---|---|\n",
            markdown,
        )
        self.assertIn(f"| {name} | all | {row} |", markdown)

    def test_report_takes_the_records(self):
        results = self._report()

        markdown = (self.out / "results.md").read_text()
        self.assertIn(" | Expected ms (4,400 stations) | ", markdown)
        commit = "a" * 7 + "-dirty"
        for name in _VARIANTS:
            with self.subTest(name=name):
                record = self._record(name)
                variant = results["variants"][name]
                self.assertEqual(
                    (variant["head"], variant["dirty"]), ("a" * 40, True)
                )
                self.assertIn(f"| {name} | {commit} | ", markdown)
                self.assertEqual(variant["trees"], record["trees"])
                self.assertEqual(variant["settings"], record["settings"])
                self.assertAlmostEqual(
                    variant["expected_milliseconds"],
                    sum(record["trees"].values()) / 6600 * 95,
                )

    def test_report_refuses_stale_predictions(self):
        table = synthetic.arv_table()
        table[synthetic.NUMBERS[0]] = (2.0, 2.0)
        arv.write_table(self.arv_path, table)

        with self.assertRaisesRegex(ValueError, "arv"):
            self._report()

    def test_report_refuses_other_parameters(self):
        changed = {
            **_VARIANTS,
            tuning.REFERENCE: hurdle.Settings(
                max_rounds=_ROUNDS, max_delta_step=10.0
            ),
        }

        with mock.patch.object(tuning, "VARIANTS", changed):
            with self.assertRaisesRegex(ValueError, "other parameters$"):
                self._report()

    def test_report_refuses_another_variant(self):
        self._rewrite_input("variant", tuning.BASELINE)

        with self.assertRaisesRegex(ValueError, "other variant$"):
            self._report()

    def test_report_refuses_other_training_rows(self):
        self._rewrite_input("train_rows_sha256", "0" * 64)

        with self.assertRaisesRegex(ValueError, "other train_rows_sha256$"):
            self._report()

    def test_report_refuses_other_slab_grids(self):
        self._rewrite_input("slabs", ["0" * 64] * len(features.SLAB_GRIDS))

        with self.assertRaisesRegex(ValueError, "other slabs$"):
            self._report()

    def test_report_refuses_another_extension(self):
        self._rewrite_input("shindo_est", "0.0.0")

        with self.assertRaisesRegex(ValueError, "other shindo_est$"):
            self._report()

    def test_report_without_a_logit_slope(self):
        # Every probability lies below the bins of the logit slopes.
        self._rewrite_probabilities(lambda size: np.full(size, 0.1))

        results = self._report()

        for name in _VARIANTS:
            with self.subTest(name=name):
                hurdle_values = results["variants"][name]["hurdle"]
                self.assertEqual(
                    [part["slope"] for part in hurdle_values["slopes"]],
                    [None] * 5,
                )
                self.assertIsNone(hurdle_values["logit_slope"])
                self.assertIn(hurdle_values["threshold"], evaluate.THRESHOLDS)
                self.assertEqual(
                    list(results["variants"][name]["groups"]), list(runs.GROUPS)
                )


class StationTermReportTest(_Directory):

    def test_report_reads_variants_trained_with_the_term(self):
        self._run(term=True)

        self._report(term=True)

        self.assertTrue((self.out / "results.json").exists())

    def test_report_refuses_records_of_the_other_kind(self):
        self._run(variants=(tuning.BASELINE,))
        self._run(variants=(tuning.REFERENCE,), term=True)

        for term in (False, True):
            with self.subTest(term=term):
                with self.assertRaisesRegex(
                    ValueError, "trained with other station_term$"
                ):
                    self._report(term=term)


class PartialReportTest(_Directory):

    def test_report_needs_a_trained_variant(self):
        with self.assertRaisesRegex(ValueError, "no variant"):
            self._report()

    def test_report_without_the_reference(self):
        self._run(variants=(tuning.BASELINE,))

        results = self._report()

        self.assertEqual(list(results["variants"]), [tuning.BASELINE])
        self.assertEqual(
            results["differences"], {group: {} for group in runs.GROUPS}
        )


class MainTest(_Directory):

    def _arguments(self):
        return [
            f"--dataset={self.dataset_path}",
            f"--arv={self.arv_path}",
            f"--out={self.out}",
        ]

    def test_main_runs_and_reports(self):
        arguments = self._arguments()
        output = io.StringIO()

        with contextlib.redirect_stdout(output):
            ran = tuning.main(
                ["run", *arguments, "--variant", "baseline", "guard"]
            )
            reported = tuning.main(["report", *arguments])

        self.assertEqual((ran, reported), (0, 0))
        self.assertEqual(
            sorted(path.name for path in self.out.iterdir()),
            [*_VARIANTS, "results.json", "results.md"],
        )
        self.assertEqual(
            output.getvalue(), (self.out / "results.md").read_text()
        )

    def test_main_takes_repeated_variants(self):
        repeated = ["--variant", "baseline", "--variant", "guard"]

        with mock.patch.object(tuning, "run") as run:
            status = tuning.main(["run", *self._arguments(), *repeated])

        self.assertEqual(status, 0)
        self.assertEqual(
            run.call_args.kwargs["variants"], ["baseline", "guard"]
        )

    def test_main_passes_station_term(self):
        for command, flags, expected in (
            ("run", ["--station-term"], True),
            ("report", ["--station-term"], True),
            ("run", [], False),
            ("report", [], False),
        ):
            with self.subTest(command=command, flags=flags):
                patch = mock.patch.object(tuning, command)
                with patch as mocked, contextlib.redirect_stdout(io.StringIO()):
                    tuning.main([command, *self._arguments(), *flags])

                self.assertIs(
                    mocked.call_args.kwargs["station_term"], expected
                )

    def test_main_keeps_the_station_term_in_its_own_directory(self):
        self.assertNotEqual(tuning.STATION_TERM_OUT, tuning.DEFAULT_OUT)
        for command, out_at in (("run", 2), ("report", 0)):
            for flags, expected in (
                ([], tuning.DEFAULT_OUT),
                (["--station-term"], tuning.STATION_TERM_OUT),
                (["--station-term", f"--out={self.out}"], self.out),
            ):
                with self.subTest(command=command, flags=flags):
                    patch = mock.patch.object(tuning, command, return_value="")
                    with patch as mocked:
                        tuning.main([command, *flags])

                    self.assertEqual(mocked.call_args.args[out_at], expected)

    def test_station_term_defaults_to_the_uniform_table(self):
        for command, arv_at in (("run", 1), ("report", 2)):
            for flags, expected in (
                ([], arv.DEFAULT_TABLE),
                (["--station-term"], arv.UNIFORM_TABLE),
                (["--arv=x.csv"], pathlib.Path("x.csv")),
                (["--station-term", "--arv=x.csv"], pathlib.Path("x.csv")),
            ):
                with self.subTest(command=command, flags=flags):
                    patch = mock.patch.object(tuning, command, return_value="")
                    with patch as mocked:
                        tuning.main([command, *flags])

                    self.assertEqual(mocked.call_args.args[arv_at], expected)

    def test_main_reports_errors(self):
        with self.assertLogs(tuning.__name__, "ERROR"):
            status = tuning.main(["report", *self._arguments()])

        self.assertEqual(status, 1)


if __name__ == "__main__":
    unittest.main()
