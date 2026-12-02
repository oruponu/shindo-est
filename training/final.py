# Copyright 2026 oruponu
# SPDX-License-Identifier: MIT
"""Holds the chosen settings and measures them once on 2020 to 2024.

SETTINGS and HURDLE are what the user chose on 2026-11-30 from the tuning
stage of 2026-11-29: a classifier whose leaf outputs are capped, a regressor
that weighs each row by its intensity class, and the threshold and the logit
per intensity that the rules of training.evaluate gave for that classifier.
The quakes from 2020 on are measured only once, so evaluate refuses to run
again after either changes.

evaluate trains on the rows of TRAINING_YEARS at the stations not held out
and measures the rows of TEST_YEARS at every station, among the stations
with a Cabinet Office ARV and without the suspicious unfelt rows of shallow
quakes. The candidates for the largest display of each quake keep every
station with that ARV, the suspicious ones too, since only their predictions
are taken. evaluate records its inputs, so that a stopped evaluation resumes
and a finished one is reported again only from the same inputs; other
inputs, or changes in the repository, stop it with FinalRunError before it
writes.

build trains the distributed model on every year and every station, from
the inputs and the settings that were evaluated: early stopping on a tenth
of the quakes sets the rounds, and the models train again on every row for
a tenth more of them. It writes them with the manifest, which shindo-est
pack turns into a model file. check then compares that model file with the
LightGBM models on every candidate of the quakes of TEST_YEARS.

Usage:
    python -m training.final evaluate [--dataset PATH] [--arv PATH]
        [--out DIR]
    python -m training.final build [--dataset PATH] [--arv PATH] [--out DIR]
    python -m training.final check --model PATH [--dataset PATH] [--arv PATH]
        [--out DIR]
"""

import argparse
from collections.abc import Mapping, Sequence
import dataclasses
import json
import logging
import math
import pathlib
import statistics
import subprocess
import sys
import time
from typing import Any

import lightgbm
import numpy as np
import numpy.typing as npt

import shindo_est
from training import arv
from training import dataset
from training import evaluate as metrics
from training import features
from training import hurdle
from training import runs
from training import selection
from training import sources

SETTINGS = hurdle.Settings(max_delta_step=20.0, weighted_regression=True)
HURDLE = metrics.HurdleValues(
    felt_probability=0.35,
    felt_floor=0.5,
    unfelt_ceiling=0.49,
    logit_per_intensity=1.4,
)
SOURCES = ("cabinet_office",)
CASE = "cabinet_office"
TRAINING_YEARS = (2004, 2019)
TEST_YEARS = (2020, 2024)
# The years of the distributed model, which the manifest names.
BUILD_YEARS = (TRAINING_YEARS[0], TEST_YEARS[1])
OFFSETS = (0.0, 0.2)
DEFAULT_OUT = features.REPOSITORY / "training" / "data" / "final"
EVALUATION = "evaluation"
RESULTS_JSON = "results.json"
RESULTS_MARKDOWN = "results.md"
# The RMSE over the felt rows of 2020 to 2024 of the previous model, on all
# stations and on the held-out ones, shown beside the results for reference.
PREVIOUS_RMSE: Mapping[str, float] = {"all": 0.443, "held_out": 0.504}
MODEL_ID = "jma-2004-2024-cabinet-office-1"
MODEL = "model"
MANIFEST = "manifest.txt"
BUILD_RECORD = "build.json"
CHECK_RECORD = "check.json"
# The largest difference between the probabilities, or the regression
# values, of a model file and of LightGBM that check accepts.
TOLERANCE = 1e-6

# The measures in the Markdown table, and where each one is.
_COLUMNS = (
    ("summary", "felt_rows"),
    ("summary", "felt_bias"),
    ("summary", "felt_rmse"),
    ("summary", "strong4_rmse"),
    ("summary", "strong5_capture"),
    ("summary", "ets"),
    ("summary", "pod"),
    ("summary", "far"),
    ("summary", "weak_over_class"),
    ("summary", "calibration_total"),
    ("max", "max_bias"),
    ("max", "max_rmse"),
    ("max", "max_under_class"),
)
_BREAKDOWN_COLUMNS = ("low", "high", "rows", "bias", "rmse")
_WARM_UP = 3
_TIMED = 20
# The values of the manifest that describe the data.
_ARV_SOURCE = (
    "Cabinet Office seismic intensity increments on a 250 m mesh (minus one"
    " sigma), as ARV = 10^(increment / 1.72) rounded to 3 decimals, at"
    " station positions in whole minutes"
)
_TRAINING_PERIOD = (
    "Quakes from 2004-01-01 to 2024-12-31 in the JMA seismic intensity"
    " bulletin"
)
_TRAINING_CONDITIONS = (
    "Quakes with a maximum intensity of 3 or more and a JMA magnitude;"
    " stations in code_p.dat with a Cabinet Office ARV; unfelt stations"
    " beyond max(2 x the farthest felt distance, 50 km) sampled at 3% with"
    " weight 1/0.03"
)
_MODEL_SOURCES = (
    "Source: Japan Meteorological Agency website"
    " (https://www.data.jma.go.jp/eqev/data/bulletin/shindo_e.html), edited",
    "Cabinet Office, study group on the model of earthquakes directly beneath"
    " the Tokyo metropolitan area"
    " (https://www.geospatial.jp/ckan/dataset/1312), edited",
    "Slab2: Hayes, G., 2018, U.S. Geological Survey data release,"
    " https://doi.org/10.5066/F7PV6JNV",
)

_logger = logging.getLogger(__name__)

type _Json = dict[str, Any]
# The probability, the regression value, and the intensity class of each
# pair of a quake and a station.
type _Predictions = tuple[
    npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.int32]
]


class FinalRunError(Exception):
    """The final evaluation or build may not run in the present state."""


def evaluation_split(
    data: dataset.Dataset, table: selection.ArvTable
) -> selection.Split:
    """Returns the rows that the final evaluation trains on and measures.

    Args:
        data: The dataset.
        table: The ARV table.

    Returns:
        The split that trains on the rows of TRAINING_YEARS at the stations
        not held out and measures the rows of TEST_YEARS at every station,
        both among the rows of selection.usable with an ARV from SOURCES and
        without the suspicious rows of shallow quakes.
    """
    usable = selection.usable(
        data, table, sources=SOURCES, keep_suspicious=False
    )
    year = data.quake_year[data.row_quake]
    trainable = usable & ~data.station_held_out[data.row_station]
    return selection.Split(
        name=EVALUATION,
        train=trainable & _between(year, TRAINING_YEARS),
        test=usable & _between(year, TEST_YEARS),
    )


def evaluate(
    dataset_path: pathlib.Path,
    arv_path: pathlib.Path,
    out_directory: pathlib.Path,
    *,
    threads: int = 16,
) -> None:
    """Trains and predicts the evaluation split once, then measures it.

    Writes runs.FILES to out_directory/EVALUATION unless they are there from
    the same inputs. Then measures each of runs.GROUPS of stations with
    HURDLE and each of OFFSETS, breaks the displays of all stations without
    an offset down by the depth, the magnitude, and the epicentral distance,
    and writes them with PREVIOUS_RMSE to RESULTS_JSON and RESULTS_MARKDOWN
    in the same directory.

    Args:
        dataset_path: The dataset written by training.dataset.
        arv_path: The ARV table written by training.arv.
        out_directory: The directory to write to.
        threads: The number of threads computing features.

    Raises:
        features.StaleExtensionError: The installed extension is out of
            date.
        FinalRunError: The repository has changes, the evaluation was made
            from other inputs (the files, the version of shindo_est, the
            commit, SETTINGS, or HURDLE) or lacks some of its files, its
            results are there without a readable record, or the dataset has
            no rows of TEST_YEARS to measure. Nothing is written then.
        ValueError: A file cannot be read as a dataset or an ARV table.
        subprocess.CalledProcessError: git cannot tell the commit of the
            repository.
        OSError: A file cannot be read or written.
    """
    features.check_extension()
    directory = out_directory / EVALUATION
    digests, inputs = _inputs(dataset_path, arv_path, _clean_head())
    evaluated = runs.complete(directory, inputs)
    if evaluated:
        _logger.info("%s: evaluated already", directory)
    else:
        _refuse_the_record(directory, inputs)
    data = dataset.Dataset.load(dataset_path)
    table = arv.read_table(arv_path)
    split = evaluation_split(data, table)
    eligible = selection.stations_with_arv(data, table, SOURCES)
    if not evaluated:
        if not split.test.any():
            raise FinalRunError(
                f"the dataset has no rows of {TEST_YEARS[0]} to"
                f" {TEST_YEARS[1]} to measure"
            )
        trainer = runs.Trainer(
            data, table, features.read_slabs(), threads, eligible
        )
        trainer.train(CASE, split, SETTINGS, directory, inputs)
    predicted = runs.load(
        directory,
        digests,
        split,
        selection.candidates(data, split.test, eligible),
    )
    record = json.loads((directory / runs.RECORD).read_text(encoding="ascii"))
    _report(directory, data, table, predicted, record, threads)


def manifest(
    values: metrics.HurdleValues = HURDLE, model_id: str = MODEL_ID
) -> str:
    """Returns the manifest of the distributed model in its canonical form.

    The keys follow docs/model-format.md, each line ends in LF, and the
    source lines come last. training_conditions ends with SETTINGS.

    Args:
        values: The hurdle values.
        model_id: The identifier of the models.

    Returns:
        The manifest.

    Raises:
        ValueError: A hurdle value is not finite or is not written in plain
            decimal notation by repr, so its canonical form would differ.
    """
    settings = ", ".join(
        f"{name}={value}"
        for name, value in dataclasses.asdict(SETTINGS).items()
    )
    conditions = (
        f"{_TRAINING_CONDITIONS}; suspicious unfelt rows of quakes shallower"
        f" than {selection.DEEP_QUAKE_DEPTH:g} km left out; {settings}"
    )
    lines = [
        ("model_id", model_id),
        ("feature_version", str(features.FEATURE_VERSION)),
        ("feature_names", " ".join(features.FEATURE_NAMES)),
        ("hurdle_felt_probability", _plain(values.felt_probability)),
        ("hurdle_felt_floor", _plain(values.felt_floor)),
        ("hurdle_unfelt_ceiling", _plain(values.unfelt_ceiling)),
        ("hurdle_logit_per_intensity", _plain(values.logit_per_intensity)),
        ("arv_source", _ARV_SOURCE),
        ("training_period", _TRAINING_PERIOD),
        ("training_conditions", conditions),
        *(("source", source) for source in _MODEL_SOURCES),
    ]
    return "".join(f"{key}={value}\n" for key, value in lines)


def build_rows(
    data: dataset.Dataset, table: selection.ArvTable
) -> npt.NDArray[np.bool_]:
    """Returns the rows that the distributed model is trained on.

    Args:
        data: The dataset.
        table: The ARV table.

    Returns:
        The rows of BUILD_YEARS at every station, the held-out ones too,
        among the stations with an ARV from SOURCES and without the
        suspicious rows of shallow quakes.
    """
    usable = selection.usable(
        data, table, sources=SOURCES, keep_suspicious=False
    )
    year = data.quake_year[data.row_quake]
    return usable & _between(year, BUILD_YEARS)


def build(
    dataset_path: pathlib.Path,
    arv_path: pathlib.Path,
    out_directory: pathlib.Path,
    *,
    threads: int = 16,
) -> None:
    """Trains the distributed model on build_rows.

    Stops early on a tenth of the quakes to find the rounds of each model,
    then trains again on every row for hurdle.refit_rounds of them. Writes
    the two models, MANIFEST, and BUILD_RECORD last to out_directory/MODEL,
    unless they are there from the same inputs. The model is built from the
    inputs and the settings that were evaluated; only the commit may differ.

    Args:
        dataset_path: The dataset given to evaluate.
        arv_path: The ARV table given to evaluate.
        out_directory: The directory evaluate wrote to.
        threads: The number of threads computing features.

    Raises:
        features.StaleExtensionError: The installed extension is out of
            date.
        FinalRunError: The repository has changes, or the evaluation is not
            there, has not written its results, or was made from other
            inputs than the commit. Nothing is written then.
        ValueError: A file cannot be read as a dataset or an ARV table, or
            the validation quakes leave the classifier or the regressor
            without training or validation rows.
        lightgbm.basic.LightGBMError: LightGBM cannot train or save the
            models.
        subprocess.CalledProcessError: git cannot tell the commit of the
            repository.
        OSError: A file cannot be read or written.
    """
    features.check_extension()
    _, inputs = _inputs(dataset_path, arv_path, _clean_head())
    _refuse_another_evaluation(out_directory / EVALUATION, inputs)
    directory = out_directory / MODEL
    if _built(directory, inputs):
        _logger.info("%s: built already", directory)
        return
    data = dataset.Dataset.load(dataset_path)
    table = arv.read_table(arv_path)
    directory.mkdir(parents=True, exist_ok=True)
    # A check of the models that this replaces does not hold for the new.
    for name in (BUILD_RECORD, CHECK_RECORD):
        (directory / name).unlink(missing_ok=True)
    started = time.monotonic()
    rows = np.flatnonzero(build_rows(data, table))
    early, rounds, model = _train(data, table, rows, threads)
    model.classifier.save_model(directory / "classifier.txt")
    model.regressor.save_model(directory / "regressor.txt")
    (directory / MANIFEST).write_bytes(manifest().encode("ascii"))
    record = {
        "rows": len(rows),
        "early_stopping_rounds": {
            "classifier": early.classifier.best_iteration,
            "regressor": early.regressor.best_iteration,
        },
        "refit_rounds": dataclasses.asdict(rounds),
        "seconds": round(time.monotonic() - started, 1),
        "inputs": inputs,
    }
    (directory / BUILD_RECORD).write_text(
        json.dumps(record, indent=2) + "\n", encoding="ascii"
    )
    _logger.info("%s: built in %.1f s", directory, record["seconds"])


def check(
    model_path: pathlib.Path,
    dataset_path: pathlib.Path,
    arv_path: pathlib.Path,
    out_directory: pathlib.Path,
    *,
    threads: int = 16,
    values: metrics.HurdleValues = HURDLE,
    slabs: shindo_est.SlabGeometry | None = None,
    expected_manifest: str | None = None,
) -> None:
    """Checks a model file against the LightGBM models that build wrote.

    For every candidate of the quakes of TEST_YEARS, the model file and the
    LightGBM models on float32 features must give probabilities and
    regression values within TOLERANCE of each other and the same intensity
    class. Then writes CHECK_RECORD to out_directory/MODEL with the number
    of pairs, the largest differences, the size of the model file, and the
    median time to predict the stations in operation.

    Args:
        model_path: The model file packed from the files build wrote.
        dataset_path: The dataset given to build.
        arv_path: The ARV table given to build.
        out_directory: The directory build wrote to.
        threads: The number of threads computing features.
        values: The hurdle values that give the LightGBM displays.
        slabs: The slab geometry of the LightGBM features, None for that of
            the repository. The repository's grids must be the ones build
            read either way.
        expected_manifest: The manifest the model file must hold, None for
            manifest(values).

    Raises:
        ValueError: A candidate's predictions differ; the message names the
            first such quake and station. Also when the models were built
            from another dataset, ARV table, or set of slab grids, the
            manifest differs, the dataset has no candidates of TEST_YEARS,
            or a file cannot be read as a model file, a dataset, or an ARV
            table.
        lightgbm.basic.LightGBMError: The LightGBM models that build writes
            are not there or cannot be read.
        features.StaleExtensionError: The installed extension is out of
            date.
        OSError: A file cannot be read or written, as BUILD_RECORD before a
            build.
    """
    features.check_extension()
    directory = out_directory / MODEL
    _refuse_other_files(directory, dataset_path, arv_path)
    model = shindo_est.Model.open(model_path)
    if expected_manifest is None:
        expected_manifest = manifest(values)
    if model.manifest != expected_manifest:
        raise ValueError(f"{model_path}: the manifest is not the one built")
    boosters = hurdle.Hurdle(
        classifier=lightgbm.Booster(model_file=directory / "classifier.txt"),
        regressor=lightgbm.Booster(model_file=directory / "regressor.txt"),
    )
    # The files are the ones built, so an earlier check of them no longer
    # holds if this comparison fails.
    (directory / CHECK_RECORD).unlink(missing_ok=True)
    data = dataset.Dataset.load(dataset_path)
    table = arv.read_table(arv_path)
    eligible = selection.stations_with_arv(data, table, SOURCES)
    pairs = _test_candidates(data, table, eligible)
    expected = _lightgbm_predictions(
        boosters,
        data,
        table,
        pairs,
        features.read_slabs() if slabs is None else slabs,
        values,
        threads,
    )
    station_arv = _station_arv(data, table)
    actual = _model_predictions(model, data, pairs, station_arv)
    _refuse_differences(data, pairs, actual, expected)
    record = _check_record(
        model,
        model_path,
        data,
        pairs,
        (actual, expected),
        _stations_in_operation(data, eligible),
        station_arv,
    )
    (directory / CHECK_RECORD).write_text(
        json.dumps(record, indent=2) + "\n", encoding="ascii"
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Runs the command line.

    Args:
        argv: The arguments after the program name. None reads sys.argv.

    Returns:
        The exit status: 0 on success, 1 when evaluate, build, or check
        raises one of the errors listed in its Raises section.
    """
    arguments = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    files = (arguments.dataset, arguments.arv, arguments.out)
    try:
        if arguments.command == "evaluate":
            evaluate(*files)
            output = arguments.out / EVALUATION / RESULTS_MARKDOWN
        elif arguments.command == "build":
            build(*files)
            output = arguments.out / MODEL / BUILD_RECORD
        else:
            check(arguments.model, *files)
            output = arguments.out / MODEL / CHECK_RECORD
        text = output.read_text(encoding="ascii")
    except (
        features.StaleExtensionError,
        FinalRunError,
        ValueError,
        lightgbm.basic.LightGBMError,
        subprocess.CalledProcessError,
        OSError,
    ) as error:
        _logger.error("%s", error)
        return 1
    print(text, end="")
    return 0


def _parser() -> argparse.ArgumentParser:
    """Returns the parser of the command line."""
    parser = argparse.ArgumentParser(prog="python -m training.final")
    commands = parser.add_subparsers(dest="command", required=True)
    evaluate_parser = commands.add_parser(
        "evaluate", help="train once and measure 2020 to 2024"
    )
    build_parser = commands.add_parser(
        "build", help="train the distributed model on every year"
    )
    check_parser = commands.add_parser(
        "check", help="check a model file against the built models"
    )
    check_parser.add_argument("--model", type=pathlib.Path, required=True)
    for command in (evaluate_parser, build_parser, check_parser):
        command.add_argument(
            "--dataset", type=pathlib.Path, default=dataset.DEFAULT_DATASET
        )
        command.add_argument(
            "--arv", type=pathlib.Path, default=arv.DEFAULT_TABLE
        )
        command.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    return parser


def _between(
    year: npt.NDArray[np.int16], years: tuple[int, int]
) -> npt.NDArray[np.bool_]:
    """Returns whether each year lies in years, both ends included."""
    inside: npt.NDArray[np.bool_] = (years[0] <= year) & (year <= years[1])
    return inside


def _inputs(
    dataset_path: pathlib.Path, arv_path: pathlib.Path, head: str
) -> tuple[dict[str, str], _Json]:
    """Returns what the evaluation is made from.

    Args:
        dataset_path: The dataset given to evaluate.
        arv_path: The ARV table given to evaluate.
        head: The commit of the repository that makes the evaluation.

    Returns:
        A tuple (digests, inputs) of the SHA-256 of the dataset and the ARV
        table by name, as runs.load takes them, and every input that the
        record holds.
    """
    digests = {
        "dataset": sources.file_sha256(dataset_path),
        "arv": sources.file_sha256(arv_path),
    }
    inputs = {
        **digests,
        "slabs": [sources.file_sha256(path) for path in features.SLAB_GRIDS],
        "shindo_est": shindo_est.__version__,
        "head": head,
        "settings": SETTINGS.parameters(),
        "hurdle": dataclasses.asdict(HURDLE),
    }
    return digests, inputs


def _refuse_the_record(
    directory: pathlib.Path, inputs: Mapping[str, object]
) -> None:
    """Raises FinalRunError if directory holds the record of an evaluation.

    Called when the evaluation is not complete from inputs, so a record
    there names other inputs or lacks some of runs.FILES. Training again
    would remove it, and with it the guard against measuring the quakes from
    2020 on again with other inputs. A record that is not there or cannot be
    read, as after a stop while writing it, leaves nothing to guard unless
    RESULTS_JSON or RESULTS_MARKDOWN is there: those are written only after
    the record, so the quakes have been measured.

    Args:
        directory: The directory evaluate writes to.
        inputs: Every input of the evaluation, as _inputs returns them.

    Raises:
        FinalRunError: The record was made from other inputs or lacks some
            of runs.FILES, or results are there without a readable record.
    """
    try:
        record = json.loads(
            (directory / runs.RECORD).read_text(encoding="ascii")
        )
    except (FileNotFoundError, ValueError):
        reported = [
            name
            for name in (RESULTS_JSON, RESULTS_MARKDOWN)
            if (directory / name).exists()
        ]
        if reported:
            files = ", ".join(reported)
            raise FinalRunError(
                f"{directory} holds {files} but no readable record; the"
                f" quakes from 2020 on are measured once, so remove"
                f" {directory} to measure again"
            ) from None
        return
    changed = _changed_keys(record, inputs)
    if changed:
        keys = ", ".join(changed)
        raise FinalRunError(
            f"{directory} was made from other inputs ({keys}); the quakes"
            f" from 2020 on are measured once, so remove {directory} to"
            " measure again"
        )
    missing = [name for name in runs.FILES if not (directory / name).exists()]
    files = ", ".join(missing)
    raise FinalRunError(
        f"{directory} misses {files} of an evaluation from the same inputs;"
        f" remove {directory} to evaluate again"
    )


def _clean_head() -> str:
    """Returns the commit of the repository, which must have no changes.

    Raises:
        FinalRunError: The repository has changes.
    """
    head, dirty = runs.revision()
    if dirty:
        raise FinalRunError(
            "the repository has changes; commit them first, so that the"
            " record names the code that made it"
        )
    return head


def _plain(value: float) -> str:
    """Returns a hurdle value in its canonical plain decimal form.

    Raises:
        ValueError: repr does not write the value in plain notation.
    """
    text = repr(float(value))
    if not math.isfinite(value) or "e" in text:
        raise ValueError(f"the hurdle value {text} has no plain decimal form")
    return text


def _refuse_another_evaluation(
    directory: pathlib.Path, inputs: Mapping[str, object]
) -> None:
    """Raises FinalRunError unless directory was evaluated from inputs.

    The evaluation must have written readable results, which come after its
    record. The commit may differ, since the code moves on after the
    evaluation.

    Args:
        directory: The directory evaluate wrote to, out_directory/EVALUATION.
        inputs: Every input of the build, as _inputs returns them.

    Raises:
        FinalRunError: The evaluation has no readable record or results, or
            was made from other inputs than the commit.
    """
    try:
        record = json.loads(
            (directory / runs.RECORD).read_text(encoding="ascii")
        )
        json.loads((directory / RESULTS_JSON).read_text(encoding="ascii"))
    except (FileNotFoundError, ValueError):
        raise FinalRunError(
            f"{directory} holds no finished evaluation; run evaluate first,"
            " so that the model is built from what was evaluated"
        ) from None
    changed = [key for key in _changed_keys(record, inputs) if key != "head"]
    if changed:
        keys = ", ".join(changed)
        raise FinalRunError(
            f"{directory} was made from other inputs ({keys}); the model is"
            " built from what was evaluated"
        )


def _changed_keys(record: object, inputs: Mapping[str, object]) -> list[str]:
    """Returns the keys whose inputs differ between a record and this run.

    Args:
        record: A record read from JSON, whose inputs are under "inputs".
        inputs: The inputs of this run.

    Returns:
        The keys of either side whose values differ, those of inputs first
        in their order, then those that only the record has.
    """
    recorded = record.get("inputs") if isinstance(record, dict) else None
    if not isinstance(recorded, dict):
        recorded = {}
    keys = [*inputs, *(key for key in recorded if key not in inputs)]
    return [key for key in keys if recorded.get(key) != inputs.get(key)]


def _refuse_other_files(
    directory: pathlib.Path, dataset_path: pathlib.Path, arv_path: pathlib.Path
) -> None:
    """Raises ValueError unless build used the files that check reads.

    The slab grids are features.SLAB_GRIDS, which build always reads.

    Args:
        directory: The directory build wrote to, out_directory/MODEL.
        dataset_path: The dataset that check reads.
        arv_path: The ARV table that check reads.

    Raises:
        ValueError: The record of directory names another dataset, ARV
            table, or slab grids, or cannot be read as JSON.
        OSError: The record is not there.
    """
    record = json.loads((directory / BUILD_RECORD).read_text(encoding="ascii"))
    inputs = record.get("inputs", {}) if isinstance(record, dict) else {}
    digests = {
        ("dataset", "dataset"): sources.file_sha256(dataset_path),
        ("arv", "ARV table"): sources.file_sha256(arv_path),
        ("slabs", "set of slab grids"): [
            sources.file_sha256(path) for path in features.SLAB_GRIDS
        ],
    }
    for (key, label), digest in digests.items():
        if inputs.get(key) != digest:
            raise ValueError(f"{directory} was built from another {label}")


def _built(directory: pathlib.Path, inputs: Mapping[str, object]) -> bool:
    """Returns whether build wrote every file of directory from inputs."""
    names = ("classifier.txt", "regressor.txt", MANIFEST, BUILD_RECORD)
    if not all((directory / name).exists() for name in names):
        return False
    try:
        record = json.loads(
            (directory / BUILD_RECORD).read_text(encoding="ascii")
        )
    except ValueError:
        return False
    return isinstance(record, dict) and record.get("inputs") == inputs


def _train(
    data: dataset.Dataset,
    table: selection.ArvTable,
    rows: npt.NDArray[np.intp],
    threads: int,
) -> tuple[hurdle.Hurdle, hurdle.Rounds, hurdle.Hurdle]:
    """Trains on some rows with SETTINGS, early stopping and then refitting.

    Args:
        data: The dataset.
        table: The ARV table.
        rows: The index of each row to train on in the dataset.
        threads: The number of threads computing features.

    Returns:
        A tuple (early, rounds, model) of the models that stopped early, the
        rounds of the refit, and the models refitted on every row.
    """
    values, names = selection.feature_matrix(
        data,
        data.row_quake[rows],
        data.row_station[rows],
        table,
        CASE,
        features.read_slabs(),
        threads=threads,
    )
    felt = data.felt[rows]
    observed = data.observed[rows]
    weight = data.weight[rows]
    early = hurdle.fit(
        values,
        names,
        data.row_quake[rows],
        felt,
        observed,
        weight,
        settings=SETTINGS,
    )
    rounds = hurdle.refit_rounds(early)
    model = hurdle.refit(
        values, names, felt, observed, weight, settings=SETTINGS, rounds=rounds
    )
    return early, rounds, model


def _station_arv(
    data: dataset.Dataset, table: selection.ArvTable
) -> npt.NDArray[np.float64]:
    """Returns the Cabinet Office ARV of each station, NaN without one."""
    station_arv = np.full(len(data.station_number), math.nan)
    for at, number in enumerate(data.station_number):
        # The Cabinet Office's ARV comes first in each entry of the table.
        value = table.get(str(number), (None, None))[0]
        if value is not None:
            station_arv[at] = value
    return station_arv


def _hypocenter(data: dataset.Dataset, quake: int) -> shindo_est.Hypocenter:
    """Returns the hypocenter of a quake of the dataset."""
    return shindo_est.Hypocenter(
        float(data.quake_latitude[quake]),
        float(data.quake_longitude[quake]),
        float(data.quake_depth[quake]),
        float(data.quake_magnitude[quake]),
    )


def _lightgbm_predictions(
    boosters: hurdle.Hurdle,
    data: dataset.Dataset,
    table: selection.ArvTable,
    pairs: tuple[npt.NDArray[np.int32], npt.NDArray[np.int32]],
    slabs: shindo_est.SlabGeometry,
    values: metrics.HurdleValues,
    threads: int,
) -> _Predictions:
    """Predicts pairs of a quake and a station with LightGBM.

    The features are float32, as the models were trained on them.

    Args:
        boosters: The LightGBM models.
        data: The dataset.
        table: The ARV table.
        pairs: The quake and the station of each pair, as dataset indices.
        slabs: The slab geometry of the features.
        values: The hurdle values of the displays.
        threads: The number of threads computing features.

    Returns:
        A tuple (probability, regression, classes) of the probability, the
        regression value, and the class of the display of each pair, in the
        order of the pairs.
    """
    quakes, stations = pairs
    features_of_pairs, _ = selection.feature_matrix(
        data, quakes, stations, table, CASE, slabs, threads=threads
    )
    probability, regression = boosters.predict(features_of_pairs)
    shown = metrics.display(probability, regression, values)
    return probability, regression, shindo_est.intensity_class(shown)


def _model_predictions(
    model: shindo_est.Model,
    data: dataset.Dataset,
    pairs: tuple[npt.NDArray[np.int32], npt.NDArray[np.int32]],
    station_arv: npt.NDArray[np.float64],
) -> _Predictions:
    """Predicts pairs of a quake and a station with a model file.

    Args:
        model: The model file.
        data: The dataset.
        pairs: The quake and the station of each pair, as dataset indices,
            with the pairs of each quake together as selection.candidates
            gives them. The model predicts each quake in one call.
        station_arv: The ARV of each station of the dataset.

    Returns:
        A tuple (probability, regression, classes) of the probability, the
        regression value, and the intensity class of each pair, in the
        order of the pairs.
    """
    quakes, stations = pairs
    probability = np.empty(len(quakes))
    regression = np.empty(len(quakes))
    classes = np.empty(len(quakes), dtype=np.int32)
    starts = np.flatnonzero(np.diff(quakes, prepend=-1))
    for start, stop in zip(starts, np.append(starts[1:], len(quakes))):
        sites = stations[start:stop]
        predicted = model.predict(
            _hypocenter(data, int(quakes[start])),
            data.station_latitude[sites],
            data.station_longitude[sites],
            station_arv[sites],
        )
        probability[start:stop] = predicted.probability
        regression[start:stop] = predicted.regression
        classes[start:stop] = predicted.intensity_class
    return probability, regression, classes


def _refuse_differences(
    data: dataset.Dataset,
    pairs: tuple[npt.NDArray[np.int32], npt.NDArray[np.int32]],
    actual: _Predictions,
    expected: _Predictions,
) -> None:
    """Raises ValueError at the first pair whose predictions differ.

    Args:
        data: The dataset.
        pairs: The quake and the station of each pair, as dataset indices.
        actual: The predictions of the model file.
        expected: The predictions of LightGBM.

    Raises:
        ValueError: A probability or a regression value differs by more
            than TOLERANCE, or is NaN on either side, or the classes differ.
    """
    quakes, stations = pairs
    differs = actual[2] != expected[2]
    for at in range(2):
        differs |= ~(np.abs(actual[at] - expected[at]) <= TOLERANCE)
    if not differs.any():
        return
    first = int(np.argmax(differs))
    model_file = ", ".join(repr(float(part[first])) for part in actual[:2])
    lightgbm_values = ", ".join(
        repr(float(part[first])) for part in expected[:2]
    )
    raise ValueError(
        f"quake {data.quake_id[quakes[first]]} station"
        f" {data.station_number[stations[first]]}: the model file gives"
        f" probability, regression {model_file} and class {actual[2][first]};"
        f" LightGBM gives {lightgbm_values} and class {expected[2][first]}"
    )


def _stations_in_operation(
    data: dataset.Dataset, eligible: npt.NDArray[np.bool_]
) -> npt.NDArray[np.intp]:
    """Returns the eligible stations with a start and no end.

    A period that cannot be read has both ends NaT, so its station is left
    out.
    """
    in_operation = ~np.isnat(data.station_start) & np.isnat(data.station_end)
    return np.flatnonzero(in_operation & eligible)


def _median_milliseconds(
    model: shindo_est.Model,
    hypocenter: shindo_est.Hypocenter,
    data: dataset.Dataset,
    stations: npt.NDArray[np.intp],
    station_arv: npt.NDArray[np.float64],
) -> float:
    """Returns the median time of predict for some stations, warmed up.

    Args:
        model: The model file.
        hypocenter: The hypocenter of every call.
        data: The dataset.
        stations: The stations predicted, as dataset indices.
        station_arv: The ARV of each station of the dataset, not only of
            those predicted.

    Returns:
        The median of _TIMED calls in milliseconds, after _WARM_UP calls.
    """
    sites = (
        data.station_latitude[stations],
        data.station_longitude[stations],
        station_arv[stations],
    )
    for _ in range(_WARM_UP):
        model.predict(hypocenter, *sites)
    times = []
    for _ in range(_TIMED):
        started = time.perf_counter()
        model.predict(hypocenter, *sites)
        times.append((time.perf_counter() - started) * 1000)
    return statistics.median(times)


def _test_candidates(
    data: dataset.Dataset,
    table: selection.ArvTable,
    eligible: npt.NDArray[np.bool_],
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int32]]:
    """Returns the candidate pairs of the quakes of TEST_YEARS.

    Args:
        data: The dataset.
        table: The ARV table.
        eligible: Whether each station of the dataset is eligible.

    Returns:
        A tuple (quakes, stations) of the quake and the station of each
        pair, as selection.candidates gives them.

    Raises:
        ValueError: The dataset has no candidates of TEST_YEARS.
    """
    split = evaluation_split(data, table)
    quakes, stations = selection.candidates(data, split.test, eligible)
    if quakes.size == 0:
        raise ValueError(
            f"the dataset has no candidates of {TEST_YEARS[0]} to"
            f" {TEST_YEARS[1]}"
        )
    return quakes, stations


def _check_record(
    model: shindo_est.Model,
    model_path: pathlib.Path,
    data: dataset.Dataset,
    pairs: tuple[npt.NDArray[np.int32], npt.NDArray[np.int32]],
    predictions: tuple[_Predictions, _Predictions],
    operating: npt.NDArray[np.intp],
    station_arv: npt.NDArray[np.float64],
) -> _Json:
    """Returns CHECK_RECORD of a model file whose predictions matched.

    Args:
        model: The model file.
        model_path: The path of the model file.
        data: The dataset.
        pairs: The quake and the station of each compared pair.
        predictions: The predictions of the pairs by the model file and by
            LightGBM.
        operating: The stations in operation, predicted for the timing.
        station_arv: The ARV of each station of the dataset.

    Returns:
        The number of pairs, the largest differences, the size of the model
        file, and the median time to predict the stations in operation for
        the first quake.
    """
    quake = pairs[0][0]
    actual, expected = predictions
    return {
        "pairs": len(pairs[0]),
        "largest_difference": {
            name: float(np.abs(actual[at] - expected[at]).max(initial=0.0))
            for at, name in enumerate(("probability", "regression"))
        },
        "model_bytes": model_path.stat().st_size,
        "predict_quake": str(data.quake_id[quake]),
        "predict_stations": len(operating),
        "predict_milliseconds": _median_milliseconds(
            model, _hypocenter(data, quake), data, operating, station_arv
        ),
    }


def _report(
    directory: pathlib.Path,
    data: dataset.Dataset,
    table: selection.ArvTable,
    predicted: runs.Predictions,
    record: _Json,
    threads: int,
) -> None:
    """Measures the predictions and writes RESULTS_JSON and RESULTS_MARKDOWN.

    Args:
        directory: The directory to write the results to.
        data: The dataset.
        table: The ARV table, for the distances of the breakdown.
        predicted: The predictions of the test rows.
        record: The record that runs.RECORD holds, with the settings, the
            trees, the train rows, and the test rows of the run.
        threads: The number of threads computing the distances.
    """
    measures: _Json = {}
    for offset in OFFSETS:
        measures[str(offset)] = {}
        for group, chosen in runs.groups(data).items():
            measures[str(offset)][group], _ = runs.measure(
                data, predicted, chosen, HURDLE, offset=offset
            )
    results = {
        "settings": record["settings"],
        "hurdle": dataclasses.asdict(HURDLE),
        "trees": record["trees"],
        "train_rows": record["train_rows"],
        "test_rows": record["test_rows"],
        "measures": measures,
        "breakdown": _breakdown(data, table, predicted, threads),
        "previous_rmse": dict(PREVIOUS_RMSE),
    }
    (directory / RESULTS_JSON).write_text(
        json.dumps(results, indent=2) + "\n", encoding="ascii"
    )
    (directory / RESULTS_MARKDOWN).write_text(
        _markdown(results), encoding="ascii"
    )


def _breakdown(
    data: dataset.Dataset,
    table: selection.ArvTable,
    predicted: runs.Predictions,
    threads: int,
) -> _Json:
    """Breaks the displays of all stations down by depth, Mj, and distance.

    Args:
        data: The dataset.
        table: The ARV table, for the distances of CASE.
        predicted: The predictions of the test rows.
        threads: The number of threads computing the distances.

    Returns:
        The rows of metrics.breakdown under the name of each key: depth,
        magnitude, and distance.
    """
    rows = predicted.test_rows
    quakes = data.row_quake[rows]
    shown = metrics.display(
        predicted.test_probability, predicted.test_regression, HURDLE
    )
    keys = {
        "depth": (data.quake_depth[quakes], metrics.DEPTH_EDGES),
        "magnitude": (data.quake_magnitude[quakes], metrics.MAGNITUDE_EDGES),
        "distance": (
            runs.distances(data, table, CASE, rows, threads=threads),
            metrics.DISTANCE_EDGES,
        ),
    }
    return {
        name: metrics.breakdown(
            data.felt[rows], data.observed[rows], shown, key, edges
        )
        for name, (key, edges) in keys.items()
    }


def _markdown(results: _Json) -> str:
    """Returns the results, PREVIOUS_RMSE among them, as Markdown tables."""
    lines = ["# Final evaluation on 2020 to 2024", ""]
    settings = results["settings"]
    lines += runs.markdown_table(
        ("Setting", "Value"),
        [
            ("max_delta_step", settings["max_delta_step"]),
            ("max_rounds", settings["max_rounds"]),
            ("weighted_regression", settings["weighted_regression"]),
            *results["hurdle"].items(),
            ("classifier trees", results["trees"]["classifier"]),
            ("regressor trees", results["trees"]["regressor"]),
            ("train rows", results["train_rows"]),
            ("test rows", results["test_rows"]),
        ],
    )
    lines += ["## Measures", ""]
    body: list[tuple[object, ...]] = []
    for offset, groups in results["measures"].items():
        for group in runs.GROUPS:
            measured = groups[group]
            cells = (measured[part][key] for part, key in _COLUMNS)
            body.append((offset, group, *cells))
    header = ("Offset", "Stations", *(key for _, key in _COLUMNS))
    lines += runs.markdown_table(header, body)
    lines += ["## Previous model", ""]
    lines += runs.markdown_table(
        ("Stations", "felt_rmse"), list(results["previous_rmse"].items())
    )
    for name, parts in results["breakdown"].items():
        lines += [f"## Breakdown by {name}", ""]
        lines += runs.markdown_table(
            _BREAKDOWN_COLUMNS,
            [tuple(part[key] for key in _BREAKDOWN_COLUMNS) for part in parts],
        )
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
