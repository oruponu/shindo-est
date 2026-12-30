# Copyright 2026 oruponu
# SPDX-License-Identifier: MIT
"""Holds the chosen settings and measures them once on 2020 to 2024.

SETTINGS holds the settings the user selected on 2026-11-30 based on the
results of the tuning stage on 2026-11-29: a classifier whose leaf outputs are
capped and a regressor that weights each row by its intensity class. HURDLE
holds the threshold and the logit slope per unit of intensity determined by the
rules in training.evaluate for those settings on the year split used in
training.tuning. evaluate measures the settings on the quakes from 2020 onward
once and refuses to run again if SETTINGS or HURDLE has changed.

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

Each profile in PROFILES is a kind of distributed model with its own
identifier, hurdle values, manifest, and output directory. The default one
is the model above. The no-ARV one is trained on a table giving every
station an ARV of 1.0, so its models never split on log_arv; evaluate,
build, and check refuse any other table, and build and check refuse models
that split on it. Its hurdle values come from the same rules and split as
HURDLE, with that table.

The station-term profile trains on the same uniform table, with the station
term of training.station_term in place of log_arv. evaluate computes the
terms from the training rows without the quakes used for early stopping, and
writes them beside the models. It also compares the displays by quake with
those of the finished evaluation of the profile in compare_with, the no-ARV
one. It checks that evaluation and reads its predictions before it trains,
and refuses one made from another dataset, ARV table, profile, or hurdle
values. build computes the terms anew for each of its stages, without the
quakes used for early stopping and then from every row. It writes the terms
computed from every row beside the models, with a table of them to
distribute. check predicts with the terms of the model file and, in LightGBM,
with those that build saved, and refuses a model file whose terms differ.

Usage:
    python -m training.final evaluate [--profile NAME] [--dataset PATH]
        [--arv PATH] [--out DIR] [--compare DIR]
    python -m training.final build [--profile NAME] [--dataset PATH]
        [--arv PATH] [--out DIR]
    python -m training.final check --model PATH [--profile NAME]
        [--dataset PATH] [--arv PATH] [--out DIR]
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
from typing import Any, TypedDict
import zipfile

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
from training import station_term as station_terms

SETTINGS = hurdle.Settings(max_delta_step=20.0, weighted_regression=True)
HURDLE = metrics.HurdleValues(
    felt_probability=0.35,
    felt_floor=0.5,
    unfelt_ceiling=0.49,
    logit_per_intensity=1.5,
)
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
# The station terms that build writes to distribute.
STATION_TERM_TABLE = "station_terms.csv"
CHECK_RECORD = "check.json"
# The largest difference between the probabilities, or the regression
# values, of a model file and of LightGBM that check accepts.
TOLERANCE = 1e-6

# The pairs (recorded, current) of shindo_est versions with which build
# accepts an evaluation recorded by another version than its own. Add only
# a pair whose training features were checked to be the same.
_SAME_FEATURES = frozenset({("0.1.0", "0.2.0")})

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
# The measures of a paired comparison that the Markdown tables show, for a
# group of stations and for a region. A region shows its own felt RMSE and
# ETS from the summaries instead. An interval takes two cells, low and high.
_PAIRED_GROUP_KEYS = (
    "felt_rmse",
    "other_felt_rmse",
    "felt_rmse_difference",
    "felt_rmse_interval",
    "ets",
    "other_ets",
    "ets_difference",
    "ets_interval",
    "wins",
    "losses",
    "ties",
    "top_quake",
    "difference_without_top",
)
_PAIRED_REGION_KEYS = (
    "felt_rmse_difference",
    "felt_rmse_interval",
    "ets_difference",
    "ets_interval",
    "wins",
    "losses",
    "ties",
    "top_quake",
    "difference_without_top",
)
_REGION_COLUMNS = (
    "quakes",
    "felt_rows",
    "felt_rmse",
    "other_felt_rmse",
    "ets",
    "other_ets",
    "frequency_bias",
    "other_frequency_bias",
)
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

_STATION_TERM_SOURCE = (
    "Station term z: the instrumental intensity of a station minus that"
    f" expected from the stations within {station_terms.RADIUS_KM:g} km"
    f" (Gaussian weight, sigma {station_terms.KERNEL_KM:g} km), residuals"
    f" clipped and shrunk toward 0, an unfelt record taken as"
    f" {station_terms.UNFELT_INTENSITY:g}; computed from the JMA seismic"
    f" intensity bulletin of {BUILD_YEARS[0]} to {BUILD_YEARS[1]}"
)

CABINET_OFFICE = "cabinet-office"
NO_ARV = "no-arv"
STATION_TERM = "station-term"
DEFAULT_PROFILE = CABINET_OFFICE

_logger = logging.getLogger(__name__)

type _Json = dict[str, Any]
# The probability, the regression value, and the intensity class of each
# pair of a quake and a station.
type _Predictions = tuple[
    npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.int32]
]


class FinalRunError(Exception):
    """The evaluation, build, or check may not run in the present state."""


@dataclasses.dataclass(frozen=True)
class Profile:
    """A kind of distributed model.

    Attributes:
        name: The name that --profile takes.
        model_id: The identifier of the models.
        hurdle: The hurdle values, None until they are chosen.
        arv_source: The manifest's arv_source.
        training_conditions: The start of the manifest's
            training_conditions, before the rows left out and SETTINGS.
        sources: The manifest's source lines.
        uniform_arv: Whether the ARV table must give every station 1.0, so
            that the models never split on log_arv.
        default_out: The directory written to without --out.
        previous_rmse: The RMSE of a previous model on all stations and on
            the held-out ones, shown beside the results, or None.
        station_term: Whether the models train on the station term in place
            of log_arv.
        station_term_source: What the station term is and where it comes
            from, for the manifest, or None.
        compare_with: The name of the profile whose finished evaluation
            this one is compared with, or None.
    """

    name: str
    model_id: str
    hurdle: metrics.HurdleValues | None
    arv_source: str
    training_conditions: str
    sources: tuple[str, ...]
    uniform_arv: bool
    default_out: pathlib.Path
    previous_rmse: Mapping[str, float] | None
    station_term: bool = False
    station_term_source: str | None = None
    compare_with: str | None = None


def _cabinet_office() -> Profile:
    """Returns the default profile from the module's constants.

    It is built on each call, so that it always holds the constants'
    present values.
    """
    return Profile(
        name=CABINET_OFFICE,
        model_id=MODEL_ID,
        hurdle=HURDLE,
        arv_source=_ARV_SOURCE,
        training_conditions=_TRAINING_CONDITIONS,
        sources=_MODEL_SOURCES,
        uniform_arv=False,
        default_out=DEFAULT_OUT,
        previous_rmse=PREVIOUS_RMSE,
    )


_NO_ARV_PROFILE = Profile(
    name=NO_ARV,
    model_id="jma-2004-2024-no-arv-1",
    hurdle=metrics.HurdleValues(
        felt_probability=0.35,
        felt_floor=0.5,
        unfelt_ceiling=0.49,
        logit_per_intensity=1.4,
    ),
    arv_source=(
        "none (every site's ARV was 1.0 in training; the models do not use"
        " log_arv)"
    ),
    training_conditions=(
        "Quakes with a maximum intensity of 3 or more and a JMA magnitude;"
        " stations in code_p.dat inside the first-order meshes; unfelt"
        " stations beyond max(2 x the farthest felt distance, 50 km) sampled"
        " at 3% with weight 1/0.03"
    ),
    sources=(_MODEL_SOURCES[0], _MODEL_SOURCES[2]),
    uniform_arv=True,
    default_out=features.REPOSITORY / "training" / "data" / "final-no-arv",
    previous_rmse=None,
)

PROFILES: Mapping[str, Profile] = {
    CABINET_OFFICE: _cabinet_office(),
    NO_ARV: _NO_ARV_PROFILE,
    STATION_TERM: dataclasses.replace(
        _NO_ARV_PROFILE,
        name=STATION_TERM,
        model_id="jma-2004-2024-station-term-1",
        hurdle=metrics.HurdleValues(
            felt_probability=0.35,
            felt_floor=0.5,
            unfelt_ceiling=0.49,
            logit_per_intensity=1.5,
        ),
        default_out=(
            features.REPOSITORY / "training" / "data" / "final-station-term"
        ),
        station_term=True,
        station_term_source=_STATION_TERM_SOURCE,
        compare_with=NO_ARV,
    ),
}


def arv_splits(booster: lightgbm.Booster) -> int:
    """Returns how many times a model splits on station_term.COLUMN.

    The column is log_arv, or the station term in the models of a profile
    with station_term. Every split node is counted. feature_importance would
    leave out the splits without a gain.

    Args:
        booster: A model trained on features.FEATURE_NAMES or
            station_term.FEATURE_NAMES.
    """
    trees = booster.dump_model()["tree_info"]
    nodes = [tree["tree_structure"] for tree in trees]
    count = 0
    while nodes:
        node = nodes.pop()
        if "split_feature" in node:
            count += node["split_feature"] == station_terms.COLUMN
            nodes += (node["left_child"], node["right_child"])
    return count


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
        both among the rows of selection.usable.
    """
    usable = selection.usable(data, table)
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
    profile: Profile | None = None,
    compare_directory: pathlib.Path | None = None,
) -> None:
    """Trains and predicts the evaluation split once, then measures it.

    Writes runs.FILES to out_directory/EVALUATION unless they are there from
    the same inputs; a profile with station_term also writes
    runs.STATION_TERMS. Then measures each of runs.GROUPS of stations with
    the profile's hurdle values and each of OFFSETS, breaks the displays of
    all stations without an offset down by the depth, the magnitude, and the
    epicentral distance, and writes them with the model's identifier and
    the profile's previous_rmse to RESULTS_JSON and RESULTS_MARKDOWN in the
    same directory.

    A profile with station_term adds "station_term" to the results: "rows",
    the number of rows given to station_term.fit, which are the training
    rows without the rows of the validation quakes that hurdle.fit stops
    early on ("excluded"); "quakes", "first_year", and "last_year" of those
    rows; "stations", the number of stations whose terms have a weight above
    0; and "validation_quakes", the number of quakes left out.

    A profile with compare_with also compares its predictions with those of
    the finished evaluation of that profile on the same rows and adds
    "comparison" to the results: the profile's name, model identifier, and
    hurdle values as "with", "model_id", and "hurdle", and for each of
    runs.GROUPS and for each region of the evaluated quakes, the paired
    comparison of the two displays at offset 0, each with the hurdle values
    of its own profile. A comparison or a measure that cannot be computed
    is None.

    Args:
        dataset_path: The dataset written by training.dataset.
        arv_path: The ARV table written by training.arv.
        out_directory: The directory to write to.
        threads: The number of threads computing features.
        profile: The kind of model, None for the default profile.
        compare_directory: The EVALUATION directory of the profile to compare
            with, None for that of its default_out. Only for a profile
            with compare_with.

    Raises:
        features.StaleExtensionError: The installed extension is out of
            date.
        FinalRunError: The repository has changes, the evaluation was made
            from other inputs (the files, the version of shindo_est, the
            commit, SETTINGS, or the hurdle values) or lacks some of its
            files, its results are there without a readable record, or the
            dataset has no rows of TEST_YEARS to measure. Also when the
            profile's hurdle values are not chosen, or it needs a uniform
            ARV table and arv_path is not one. Also when the evaluation to
            compare with is not finished, was made from another dataset,
            ARV table, profile, or hurdle values, or has no predictions of
            the same rows, or when compare_directory is given for a profile
            without compare_with. Nothing is written then, and nothing is
            trained.
        ValueError: A file cannot be read as a dataset or an ARV table.
        subprocess.CalledProcessError: git cannot tell the commit of the
            repository.
        OSError: A file cannot be read or written.
    """
    profile = _resolve(profile)
    if compare_directory is not None and profile.compare_with is None:
        raise FinalRunError(
            f"the {profile.name} profile compares with no other evaluation,"
            " so it takes no comparison directory"
        )
    features.check_extension()
    _refuse_the_profile(profile, arv_path)
    directory = out_directory / EVALUATION
    digests, inputs = _inputs(dataset_path, arv_path, _clean_head(), profile)
    other = None
    if profile.compare_with is not None:
        other = PROFILES[profile.compare_with]
        if compare_directory is None:
            compare_directory = other.default_out / EVALUATION
        _refuse_the_comparison(compare_directory, other, inputs)
    evaluated = runs.complete(
        directory, inputs, station_term=profile.station_term
    )
    if evaluated:
        _logger.info("%s: evaluated already", directory)
    else:
        _refuse_the_record(
            directory, inputs, station_term=profile.station_term
        )
    data = dataset.Dataset.load(dataset_path)
    table = arv.read_table(arv_path)
    split = evaluation_split(data, table)
    eligible = selection.stations_with_arv(data, table)
    if not evaluated and not split.test.any():
        raise FinalRunError(
            f"the dataset has no rows of {TEST_YEARS[0]} to"
            f" {TEST_YEARS[1]} to measure"
        )
    candidates = selection.candidates(data, split.test, eligible)
    compared = None
    if other is not None and compare_directory is not None:
        compared = (
            other,
            _read_the_comparison(
                compare_directory, digests, split, candidates
            ),
        )
    if not evaluated:
        trainer = runs.Trainer(
            data,
            table,
            features.read_slabs(),
            threads,
            eligible,
            station_term=profile.station_term,
        )
        trainer.train(split, SETTINGS, directory, inputs)
    predicted = runs.load(directory, digests, split, candidates)
    record = json.loads((directory / runs.RECORD).read_text(encoding="ascii"))
    _report(
        directory,
        data,
        table,
        predicted,
        record,
        threads,
        profile,
        split,
        compared,
    )


def manifest(
    values: metrics.HurdleValues | None = None,
    model_id: str | None = None,
    *,
    profile: Profile | None = None,
) -> str:
    """Returns the manifest of the distributed model in its canonical form.

    The keys follow docs/model-format.md, each line ends in LF, and the
    source lines come last. training_conditions ends with SETTINGS. For a
    profile with station_term, feature_version and feature_names are those of
    training.station_term, and the profile's station_term_source is added.

    Args:
        values: The hurdle values, None for those of the profile.
        model_id: The identifier of the models, None for that of the
            profile.
        profile: The kind of model, None for the default profile.

    Returns:
        The manifest.

    Raises:
        ValueError: A hurdle value is not finite or is not written in plain
            decimal notation by repr, so its canonical form would differ.
        FinalRunError: values is None and the profile's hurdle values are
            not chosen.
    """
    profile = _resolve(profile)
    if values is None:
        values = _chosen(profile)
    if model_id is None:
        model_id = profile.model_id
    settings = ", ".join(
        f"{name}={value}"
        for name, value in dataclasses.asdict(SETTINGS).items()
    )
    conditions = (
        f"{profile.training_conditions}; suspicious unfelt rows of quakes"
        f" shallower"
        f" than {selection.DEEP_QUAKE_DEPTH:g} km left out; {settings}"
    )
    version = features.FEATURE_VERSION
    names: Sequence[str] = features.FEATURE_NAMES
    if profile.station_term:
        version = station_terms.FEATURE_VERSION
        names = station_terms.FEATURE_NAMES
    lines = [
        ("model_id", model_id),
        ("feature_version", str(version)),
        ("feature_names", " ".join(names)),
        ("hurdle_felt_probability", _plain(values.felt_probability)),
        ("hurdle_felt_floor", _plain(values.felt_floor)),
        ("hurdle_unfelt_ceiling", _plain(values.unfelt_ceiling)),
        ("hurdle_logit_per_intensity", _plain(values.logit_per_intensity)),
        ("arv_source", profile.arv_source),
    ]
    if profile.station_term_source is not None:
        lines.append(("station_term_source", profile.station_term_source))
    lines += [
        ("training_period", _TRAINING_PERIOD),
        ("training_conditions", conditions),
        *(("source", source) for source in profile.sources),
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
        among the rows of selection.usable.
    """
    usable = selection.usable(data, table)
    year = data.quake_year[data.row_quake]
    return usable & _between(year, BUILD_YEARS)


def build(
    dataset_path: pathlib.Path,
    arv_path: pathlib.Path,
    out_directory: pathlib.Path,
    *,
    threads: int = 16,
    profile: Profile | None = None,
) -> None:
    """Trains the distributed model on build_rows.

    Stops early on a tenth of the quakes to find the rounds of each model,
    then trains again on every row for hurdle.refit_rounds of them. Writes
    the two models, MANIFEST, and BUILD_RECORD last to out_directory/MODEL,
    unless they are there from the same inputs. The model is built from the
    inputs and the settings that were evaluated; only the commit may differ,
    and the version of shindo_est when its features were checked to be the
    same as those of the recorded version (_SAME_FEATURES).

    A profile with station_term trains on the station term in place of
    log_arv: it stops early on the terms computed from the rows of
    runs.term_rows and refits on the terms computed from every row. Before
    BUILD_RECORD, it also writes the latter to runs.STATION_TERMS and their
    table to STATION_TERM_TABLE. BUILD_RECORD then holds "station_term":
    "stations", the number of stations in the table, and the "minimum" and
    "maximum" of its terms.

    Args:
        dataset_path: The dataset given to evaluate.
        arv_path: The ARV table given to evaluate.
        out_directory: The directory evaluate wrote to.
        threads: The number of threads computing features.
        profile: The kind of model, None for the default profile.

    Raises:
        features.StaleExtensionError: The installed extension is out of
            date.
        FinalRunError: The repository has changes, or the evaluation is not
            there, has not written its results, or was made from other
            inputs than the commit and a version of shindo_est listed as
            having the same features. Also when the profile's hurdle values
            are not chosen, it needs a uniform ARV table and arv_path is not
            one, or its models must not split on log_arv and do. Nothing is
            written then.
        ValueError: A file cannot be read as a dataset or an ARV table, or
            the validation quakes leave the classifier or the regressor
            without training or validation rows.
        lightgbm.basic.LightGBMError: LightGBM cannot train or save the
            models.
        subprocess.CalledProcessError: git cannot tell the commit of the
            repository.
        OSError: A file cannot be read or written.
    """
    profile = _resolve(profile)
    features.check_extension()
    _refuse_the_profile(profile, arv_path)
    _, inputs = _inputs(dataset_path, arv_path, _clean_head(), profile)
    _refuse_another_evaluation(out_directory / EVALUATION, inputs)
    directory = out_directory / MODEL
    if _built(directory, inputs, station_term=profile.station_term):
        if profile.uniform_arv:
            _refuse_arv_splits(profile, _arv_splits(_read_models(directory)))
        _logger.info("%s: built already", directory)
        return
    data = dataset.Dataset.load(dataset_path)
    table = arv.read_table(arv_path)
    started = time.monotonic()
    rows = np.flatnonzero(build_rows(data, table))
    early, rounds, model, terms = _train(
        data, table, rows, threads, station_term=profile.station_term
    )
    _refuse_arv_splits(profile, _arv_splits(model))
    directory.mkdir(parents=True, exist_ok=True)
    # A check of the models that this replaces does not hold for the new.
    for name in (BUILD_RECORD, CHECK_RECORD):
        (directory / name).unlink(missing_ok=True)
    model.classifier.save_model(directory / "classifier.txt")
    model.regressor.save_model(directory / "regressor.txt")
    (directory / MANIFEST).write_bytes(
        manifest(profile=profile).encode("ascii")
    )
    record: _Json = {
        "rows": len(rows),
        "early_stopping_rounds": {
            "classifier": early.classifier.best_iteration,
            "regressor": early.regressor.best_iteration,
        },
        "refit_rounds": dataclasses.asdict(rounds),
        "seconds": round(time.monotonic() - started, 1),
        "inputs": inputs,
    }
    if terms is not None:
        terms.save(directory / runs.STATION_TERMS)
        station_terms.write_table(directory / STATION_TERM_TABLE, data, terms)
        distributed = terms.values[station_terms.FOLDS][terms.weight > 0]
        record["station_term"] = {
            "stations": len(distributed),
            "minimum": float(distributed.min()),
            "maximum": float(distributed.max()),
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
    values: metrics.HurdleValues | None = None,
    slabs: shindo_est.SlabGeometry | None = None,
    expected_manifest: str | None = None,
    profile: Profile | None = None,
) -> None:
    """Checks a model file against the LightGBM models that build wrote.

    For every candidate of the quakes of TEST_YEARS, the model file and the
    LightGBM models on float32 features must give probabilities and
    regression values within TOLERANCE of each other and the same intensity
    class. Then writes CHECK_RECORD to out_directory/MODEL with the number
    of pairs, the largest differences, the size of the model file, the
    median time to predict the stations in operation, and, as arv_splits,
    how many times each model splits on log_arv.

    A profile with station_term has the station term in place of log_arv.
    The model file predicts with the terms of its own table, 0 for a station
    that is not in it, and LightGBM with those that build saved to
    runs.STATION_TERMS. The two must be equal at every station of the
    dataset. CHECK_RECORD then holds station_term_splits in place of
    arv_splits, and as station_terms the number of stations of the dataset
    with a term other than 0 in the model file.

    Args:
        model_path: The model file packed from the files build wrote.
        dataset_path: The dataset given to build.
        arv_path: The ARV table given to build.
        out_directory: The directory build wrote to.
        threads: The number of threads computing features.
        values: The hurdle values that give the LightGBM displays, None for
            those of the profile.
        slabs: The slab geometry of the LightGBM features, None for that of
            the repository. The repository's grids must be the ones build
            read either way.
        expected_manifest: The manifest the model file must hold, None for
            manifest(values) of the profile.
        profile: The kind of model, None for the default profile.

    Raises:
        ValueError: A candidate's predictions differ; the message names the
            first such quake and station. Also when a station's term in the
            model file is not the one build saved, the models were built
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
        FinalRunError: The profile's hurdle values are not chosen and values
            is None, it needs a uniform ARV table and arv_path is not one, or
            its models must not split on log_arv and do.
    """
    keywords = _keyword(profile)
    profile = _resolve(profile)
    features.check_extension()
    _refuse_the_table(profile, arv_path)
    if values is None:
        values = _chosen(profile)
    directory = out_directory / MODEL
    _refuse_other_files(directory, dataset_path, arv_path)
    model = shindo_est.Model.open(model_path)
    if expected_manifest is None:
        expected_manifest = manifest(values, **keywords)
    if model.manifest != expected_manifest:
        raise ValueError(f"{model_path}: the manifest is not the one built")
    boosters = _read_models(directory)
    built_terms = None
    if profile.station_term:
        saved = station_terms.Terms.load(directory / runs.STATION_TERMS)
        built_terms = saved.values[station_terms.FOLDS]
    # The files are the ones built, so an earlier check of them no longer
    # holds if they split on log_arv or this comparison fails.
    (directory / CHECK_RECORD).unlink(missing_ok=True)
    splits = _arv_splits(boosters)
    _refuse_arv_splits(profile, splits)
    data = dataset.Dataset.load(dataset_path)
    table = arv.read_table(arv_path)
    # 0 at every station when the model file has no table of station terms.
    station_term = np.array(
        [model.station_term(str(number)) for number in data.station_number]
    )
    if built_terms is not None:
        _refuse_other_terms(data, built_terms, station_term)
    eligible = selection.stations_with_arv(data, table)
    pairs = _test_candidates(data, table, eligible)
    expected = _lightgbm_predictions(
        boosters,
        data,
        table,
        pairs,
        features.read_slabs() if slabs is None else slabs,
        values,
        threads,
        built_terms,
    )
    station_arv = _station_arv(data, table)
    actual = _model_predictions(model, data, pairs, station_arv, station_term)
    _refuse_differences(data, pairs, actual, expected)
    record = _check_record(
        model,
        model_path,
        data,
        pairs,
        (actual, expected),
        _stations_in_operation(data, eligible),
        station_arv,
        station_term,
    )
    if profile.station_term:
        record["station_term_splits"] = splits
        record["station_terms"] = int(np.count_nonzero(station_term))
    else:
        record["arv_splits"] = splits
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
    arguments = parse_arguments(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    files = (arguments.dataset, arguments.arv, arguments.out)
    # The default profile is left to the commands, which build it from the
    # module's constants.
    options = _keyword(
        None
        if arguments.profile == DEFAULT_PROFILE
        else PROFILES[arguments.profile]
    )
    try:
        if arguments.command == "evaluate":
            if arguments.compare is None:
                evaluate(*files, **options)
            else:
                evaluate(*files, compare_directory=arguments.compare, **options)
            output = arguments.out / EVALUATION / RESULTS_MARKDOWN
        elif arguments.command == "build":
            build(*files, **options)
            output = arguments.out / MODEL / BUILD_RECORD
        else:
            check(arguments.model, *files, **options)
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


def parse_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parses the command line and fills in the defaults of the profile.

    Args:
        argv: The arguments after the program name. None reads sys.argv.

    Returns:
        The arguments. Without --out, out is the profile's default_out;
        without --arv, arv is arv.UNIFORM_TABLE for a profile that needs a
        uniform table and arv.DEFAULT_TABLE for the others. For evaluate
        without --compare, compare is the EVALUATION directory under the
        default_out of the profile in compare_with, or None without one.
    """
    arguments = _parser().parse_args(argv)
    profile = PROFILES[arguments.profile]
    if arguments.out is None:
        arguments.out = profile.default_out
    if (
        arguments.command == "evaluate"
        and arguments.compare is None
        and profile.compare_with is not None
    ):
        arguments.compare = (
            PROFILES[profile.compare_with].default_out / EVALUATION
        )
    if arguments.arv is None:
        arguments.arv = (
            arv.UNIFORM_TABLE if profile.uniform_arv else arv.DEFAULT_TABLE
        )
    return arguments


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
    evaluate_parser.add_argument("--compare", type=pathlib.Path)
    for command in (evaluate_parser, build_parser, check_parser):
        command.add_argument(
            "--dataset", type=pathlib.Path, default=dataset.DEFAULT_DATASET
        )
        command.add_argument(
            "--profile", choices=tuple(PROFILES), default=DEFAULT_PROFILE
        )
        command.add_argument("--arv", type=pathlib.Path)
        command.add_argument("--out", type=pathlib.Path)
    return parser


def _between(
    year: npt.NDArray[np.int16], years: tuple[int, int]
) -> npt.NDArray[np.bool_]:
    """Returns whether each year lies in years, both ends included."""
    inside: npt.NDArray[np.bool_] = (years[0] <= year) & (year <= years[1])
    return inside


def _inputs(
    dataset_path: pathlib.Path,
    arv_path: pathlib.Path,
    head: str,
    profile: Profile,
) -> tuple[dict[str, str], _Json]:
    """Returns what the evaluation is made from.

    Args:
        dataset_path: The dataset given to evaluate.
        arv_path: The ARV table given to evaluate.
        head: The commit of the repository that makes the evaluation.
        profile: The kind of model, whose hurdle values are chosen.

    Returns:
        A tuple (digests, inputs) of the SHA-256 of the dataset and the ARV
        table by name, as runs.load takes them, and every input that the
        record holds. The name of the profile is among them unless it is
        the default one, so that the records of the default model made
        before the profiles still match.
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
        "hurdle": dataclasses.asdict(_chosen(profile)),
    }
    if profile.name != DEFAULT_PROFILE:
        inputs["profile"] = profile.name
    return digests, inputs


def _refuse_the_record(
    directory: pathlib.Path,
    inputs: Mapping[str, object],
    *,
    station_term: bool = False,
) -> None:
    """Raises FinalRunError if directory holds the record of an evaluation.

    Called when the evaluation is not complete from inputs, so a record
    there names other inputs or lacks some of runs.FILES, or lacks
    runs.STATION_TERMS with station_term. Training again would remove it,
    and with it the guard against measuring the quakes from 2020 on again
    with other inputs. A record that is not there or cannot be read, as
    after a stop while writing it, leaves nothing to guard unless
    RESULTS_JSON or RESULTS_MARKDOWN is there: those are written only after
    the record, so the quakes have been measured.

    Args:
        directory: The directory evaluate writes to.
        inputs: Every input of the evaluation, as _inputs returns them.
        station_term: Whether the evaluation trains on the station term, so
            that runs.STATION_TERMS must be there too.

    Raises:
        FinalRunError: The record was made from other inputs or lacks some
            of the files, or results are there without a readable record.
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
    names = (*runs.FILES, runs.STATION_TERMS) if station_term else runs.FILES
    missing = [name for name in names if not (directory / name).exists()]
    files = ", ".join(missing)
    raise FinalRunError(
        f"{directory} misses {files} of an evaluation from the same inputs;"
        f" remove {directory} to evaluate again"
    )


def _refuse_the_comparison(
    directory: pathlib.Path, other: Profile, inputs: Mapping[str, object]
) -> None:
    """Raises FinalRunError unless directory is a finished evaluation to use.

    The evaluation must have a readable record and results, and have been
    made from the same dataset and ARV table, as the profile other, and with
    the hurdle values of other. The commit, the settings, the slab grids,
    and the version of shindo_est may differ.

    Args:
        directory: The EVALUATION directory of the evaluation to compare
            with.
        other: The profile of that evaluation.
        inputs: Every input of this evaluation, as _inputs returns them.

    Raises:
        FinalRunError: The record or the results are not readable, or the
            record names other inputs, or the hurdle values of other are
            not chosen.
    """
    try:
        record = json.loads(
            (directory / runs.RECORD).read_text(encoding="ascii")
        )
        json.loads((directory / RESULTS_JSON).read_text(encoding="ascii"))
    except (OSError, ValueError) as error:
        raise FinalRunError(
            f"{directory} holds no readable finished evaluation of"
            f" {other.name} to compare with ({error}); run evaluate"
            f" --profile {other.name} first"
        ) from error
    expected = {
        "dataset": inputs["dataset"],
        "arv": inputs["arv"],
        "profile": None if other.name == DEFAULT_PROFILE else other.name,
        "hurdle": dataclasses.asdict(_chosen(other)),
    }
    recorded = record.get("inputs") if isinstance(record, dict) else None
    if not isinstance(recorded, dict):
        recorded = {}
    changed = [
        key for key, value in expected.items() if recorded.get(key) != value
    ]
    if changed:
        keys = ", ".join(changed)
        raise FinalRunError(
            f"{directory} was made from other inputs ({keys}) than those"
            f" expected of the {other.name} evaluation to compare with"
        )


def _read_the_comparison(
    directory: pathlib.Path,
    digests: Mapping[str, str],
    split: selection.Split,
    candidates: tuple[npt.NDArray[np.int32], npt.NDArray[np.int32]],
) -> runs.Predictions:
    """Reads the predictions of the evaluation to compare with.

    Args:
        directory: The EVALUATION directory of that evaluation.
        digests: The SHA-256 of the dataset and the ARV table.
        split: The split that this evaluation measures.
        candidates: The candidate quakes and stations of the split.

    Returns:
        The predictions of that evaluation for the test rows and the
        candidates of the split.

    Raises:
        FinalRunError: The predictions are not there, cannot be read, are not
            of the rows and the candidates of the split, or do not hold one
            finite float64 for each test row.
    """
    try:
        predicted = runs.load(directory, digests, split, candidates)
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,  # From Predictions.load when the file holds a single array.
        EOFError,
        zipfile.BadZipFile,
    ) as error:
        raise FinalRunError(
            f"{directory} has no predictions to compare with: {error}"
        ) from error
    for name, values in (
        ("test_probability", predicted.test_probability),
        ("test_regression", predicted.test_regression),
    ):
        if (
            not isinstance(values, np.ndarray)
            or values.dtype != np.float64
            or values.shape != predicted.test_rows.shape
            or not np.isfinite(values).all()
        ):
            raise FinalRunError(
                f"{directory} has no predictions to compare with: {name} does"
                " not hold one finite float64 for each test row"
            )
    return predicted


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


class _Keyword(TypedDict, total=False):
    """The profile keyword of a call, left out for the default profile.

    Attributes:
        profile: The kind of model passed on to evaluate, build, check, or
            manifest.
    """

    profile: Profile


def _keyword(profile: Profile | None) -> _Keyword:
    """Returns the keyword that passes profile on, none for None."""
    return {} if profile is None else {"profile": profile}


def _resolve(profile: Profile | None) -> Profile:
    """Returns profile, or the default profile for None."""
    return _cabinet_office() if profile is None else profile


def _chosen(profile: Profile) -> metrics.HurdleValues:
    """Returns the hurdle values of a profile.

    Raises:
        FinalRunError: They are not chosen yet.
    """
    if profile.hurdle is None:
        raise FinalRunError(
            f"the hurdle values of {profile.name} are not chosen yet; run"
            " training.tuning with its ARV table and set them in PROFILES"
        )
    return profile.hurdle


def _refuse_the_table(profile: Profile, arv_path: pathlib.Path) -> None:
    """Raises FinalRunError unless the ARV table suits the profile.

    Raises:
        FinalRunError: The profile needs a uniform ARV table and some
            station has an ARV other than 1.0.
        ValueError: The file is not an ARV table.
        OSError: The file cannot be read.
    """
    if not profile.uniform_arv:
        return
    if any(value != 1.0 for value in arv.read_table(arv_path).values()):
        raise FinalRunError(
            f"{arv_path} is not a uniform ARV table; the {profile.name}"
            " models are trained with an ARV of 1.0 at every station, as"
            " python -m training.arv --uniform writes"
        )


def _refuse_the_profile(profile: Profile, arv_path: pathlib.Path) -> None:
    """Raises FinalRunError unless the profile can evaluate or build.

    Raises:
        FinalRunError: The hurdle values are not chosen, or the ARV table
            does not suit the profile.
        ValueError: The file is not an ARV table.
        OSError: The file cannot be read.
    """
    _chosen(profile)
    _refuse_the_table(profile, arv_path)


def _read_models(directory: pathlib.Path) -> hurdle.Hurdle:
    """Reads the LightGBM models that build wrote to directory.

    Raises:
        lightgbm.basic.LightGBMError: A model is not there or cannot be
            read.
    """
    return hurdle.Hurdle(
        classifier=lightgbm.Booster(model_file=directory / "classifier.txt"),
        regressor=lightgbm.Booster(model_file=directory / "regressor.txt"),
    )


def _arv_splits(model: hurdle.Hurdle) -> dict[str, int]:
    """Returns how many times each model splits on station_term.COLUMN."""
    return {
        "classifier": arv_splits(model.classifier),
        "regressor": arv_splits(model.regressor),
    }


def _refuse_arv_splits(profile: Profile, splits: Mapping[str, int]) -> None:
    """Raises FinalRunError if models that must not split on log_arv do.

    The models of a profile with station_term have the station term in that
    column, so they may split on it.

    Raises:
        FinalRunError: The models must not split on log_arv and do.
    """
    if profile.station_term:
        return
    if profile.uniform_arv and any(splits.values()):
        counts = ", ".join(f"{name} {count}" for name, count in splits.items())
        raise FinalRunError(
            f"the {profile.name} models must not split on log_arv, but they"
            f" do ({counts})"
        )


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
    evaluation. So may the version of shindo_est when _SAME_FEATURES holds
    the pair of the recorded and the current version.

    Args:
        directory: The directory evaluate wrote to, out_directory/EVALUATION.
        inputs: Every input of the build, as _inputs returns them.

    Raises:
        FinalRunError: The evaluation has no readable record or results, or
            was made from other inputs than the commit and a version of
            shindo_est listed as having the same features.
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
    recorded = record.get("inputs") if isinstance(record, dict) else None
    version = recorded.get("shindo_est") if isinstance(recorded, dict) else None
    allowed = {"head"}
    if (
        isinstance(version, str)
        and (version, inputs.get("shindo_est")) in _SAME_FEATURES
    ):
        allowed.add("shindo_est")
    changed = [
        key for key in _changed_keys(record, inputs) if key not in allowed
    ]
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


def _built(
    directory: pathlib.Path,
    inputs: Mapping[str, object],
    *,
    station_term: bool,
) -> bool:
    """Returns whether build wrote every file of directory from inputs.

    Args:
        directory: The directory build writes to, out_directory/MODEL.
        inputs: Every input of the build, as _inputs returns them.
        station_term: Whether the models train on the station term, so that
            runs.STATION_TERMS and STATION_TERM_TABLE are among the files.
    """
    names = ["classifier.txt", "regressor.txt", MANIFEST, BUILD_RECORD]
    if station_term:
        names += [runs.STATION_TERMS, STATION_TERM_TABLE]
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
    *,
    station_term: bool,
) -> tuple[
    hurdle.Hurdle,
    hurdle.Rounds,
    hurdle.Hurdle,
    station_terms.Terms | None,
]:
    """Trains on some rows with SETTINGS, early stopping and then refitting.

    Args:
        data: The dataset.
        table: The ARV table.
        rows: The index of each row to train on in the dataset.
        threads: The number of threads computing features.
        station_term: Whether to train on the station term in place of
            log_arv.

    Returns:
        A tuple (early, rounds, model, terms) of the models that stopped
        early, the rounds of the refit, the models refitted on every row, and
        the station terms computed from every row, or None without
        station_term.
    """
    quakes, stations = data.row_quake[rows], data.row_station[rows]
    values = selection.feature_matrix(
        data,
        quakes,
        stations,
        table,
        features.read_slabs(),
        threads=threads,
    )
    names: Sequence[str] = features.FEATURE_NAMES
    if station_term:
        names = station_terms.FEATURE_NAMES
        early_terms = station_terms.fit(data, runs.term_rows(data, rows))
        early_terms.replace_column(values, quakes, stations)
    felt = data.felt[rows]
    observed = data.observed[rows]
    weight = data.weight[rows]
    early = hurdle.fit(
        values,
        names,
        quakes,
        felt,
        observed,
        weight,
        settings=SETTINGS,
    )
    rounds = hurdle.refit_rounds(early)
    terms = None
    if station_term:
        terms = station_terms.fit(data, rows)
        terms.replace_column(values, quakes, stations)
    model = hurdle.refit(
        values, names, felt, observed, weight, settings=SETTINGS, rounds=rounds
    )
    return early, rounds, model, terms


def _station_arv(
    data: dataset.Dataset, table: selection.ArvTable
) -> npt.NDArray[np.float64]:
    """Returns the ARV of each station, NaN without one."""
    return np.array(
        [table.get(str(number), math.nan) for number in data.station_number]
    )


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
    terms: npt.NDArray[np.float64] | None,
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
        terms: The station term of each station of the dataset, which takes
            the place of log_arv, or None for models trained on log_arv.

    Returns:
        A tuple (probability, regression, classes) of the probability, the
        regression value, and the class of the display of each pair, in the
        order of the pairs.
    """
    quakes, stations = pairs
    features_of_pairs = selection.feature_matrix(
        data, quakes, stations, table, slabs, threads=threads
    )
    if terms is not None:
        features_of_pairs[:, station_terms.COLUMN] = np.float32(terms[stations])
    probability, regression = boosters.predict(features_of_pairs)
    shown = metrics.display(probability, regression, values)
    return probability, regression, shindo_est.intensity_class(shown)


def _model_predictions(
    model: shindo_est.Model,
    data: dataset.Dataset,
    pairs: tuple[npt.NDArray[np.int32], npt.NDArray[np.int32]],
    station_arv: npt.NDArray[np.float64],
    station_term: npt.NDArray[np.float64],
) -> _Predictions:
    """Predicts pairs of a quake and a station with a model file.

    Args:
        model: The model file.
        data: The dataset.
        pairs: The quake and the station of each pair, as dataset indices,
            with the pairs of each quake together as selection.candidates
            gives them. The model predicts each quake in one call.
        station_arv: The ARV of each station of the dataset.
        station_term: The station term of each station of the dataset.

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
            site_station_term=station_term[sites],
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


def _refuse_other_terms(
    data: dataset.Dataset,
    built: npt.NDArray[np.float64],
    packed: npt.NDArray[np.float64],
) -> None:
    """Raises ValueError at the first station whose station terms differ.

    Terms that differ without crossing a split give the same predictions, so
    comparing the predictions is not enough.

    Args:
        data: The dataset.
        built: The term of each station that build saved.
        packed: The term of each station in the model file.

    Raises:
        ValueError: A station has two terms that are not equal.
    """
    differs = built != packed
    if not differs.any():
        return
    first = int(np.argmax(differs))
    raise ValueError(
        f"station {data.station_number[first]}: the model file has the station"
        f" term {float(packed[first])!r}; {runs.STATION_TERMS} has"
        f" {float(built[first])!r}"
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
    station_term: npt.NDArray[np.float64],
) -> float:
    """Returns the median time of predict for some stations, warmed up.

    Args:
        model: The model file.
        hypocenter: The hypocenter of every call.
        data: The dataset.
        stations: The stations predicted, as dataset indices.
        station_arv: The ARV of each station of the dataset, not only of
            those predicted.
        station_term: The station term of each station of the dataset.

    Returns:
        The median of _TIMED calls in milliseconds, after _WARM_UP calls.
    """
    sites = (
        data.station_latitude[stations],
        data.station_longitude[stations],
        station_arv[stations],
    )
    terms = station_term[stations]
    for _ in range(_WARM_UP):
        model.predict(hypocenter, *sites, site_station_term=terms)
    times = []
    for _ in range(_TIMED):
        started = time.perf_counter()
        model.predict(hypocenter, *sites, site_station_term=terms)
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
    station_term: npt.NDArray[np.float64],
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
        station_term: The station term of each station of the dataset.

    Returns:
        The number of pairs, the largest differences, the size of the model
        file, and the median time to predict the stations in operation for
        the first quake. check adds the number of splits and, for a profile
        with station_term, the number of station terms.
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
            model,
            _hypocenter(data, quake),
            data,
            operating,
            station_arv,
            station_term,
        ),
    }


def _report(
    directory: pathlib.Path,
    data: dataset.Dataset,
    table: selection.ArvTable,
    predicted: runs.Predictions,
    record: _Json,
    threads: int,
    profile: Profile,
    split: selection.Split,
    compared: tuple[Profile, runs.Predictions] | None,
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
        profile: The kind of model, whose hurdle values are chosen.
        split: The split that the predictions are of.
        compared: The profile that this one is compared with and its
            predictions of the same rows, or None.
    """
    values = _chosen(profile)
    measures: _Json = {}
    for offset in OFFSETS:
        measures[str(offset)] = {}
        for group, chosen in runs.groups(data).items():
            measures[str(offset)][group], _ = runs.measure(
                data, predicted, chosen, values, offset=offset
            )
    results = {
        "model_id": profile.model_id,
        "settings": record["settings"],
        "hurdle": dataclasses.asdict(values),
        "trees": record["trees"],
        "train_rows": record["train_rows"],
        "test_rows": record["test_rows"],
        "measures": measures,
        "breakdown": _breakdown(data, table, predicted, values, threads),
    }
    if profile.previous_rmse is not None:
        results["previous_rmse"] = dict(profile.previous_rmse)
    if profile.station_term:
        results["station_term"] = _station_term_summary(data, split, directory)
    if compared is not None:
        results["comparison"] = _compare(
            data, predicted, values, *compared
        )
    (directory / RESULTS_JSON).write_text(
        json.dumps(results, indent=2) + "\n", encoding="ascii"
    )
    (directory / RESULTS_MARKDOWN).write_text(
        _markdown(results), encoding="ascii"
    )


def _station_term_summary(
    data: dataset.Dataset, split: selection.Split, directory: pathlib.Path
) -> _Json:
    """Describes the rows that the station terms were computed from.

    Args:
        data: The dataset.
        split: The split that the models were trained on.
        directory: The directory that holds runs.STATION_TERMS.

    Returns:
        The "station_term" of the results, as evaluate describes it.
    """
    train = np.flatnonzero(split.train)
    rows = runs.term_rows(data, train)
    quakes = np.unique(data.row_quake[rows])
    years = data.quake_year[quakes]
    terms = station_terms.Terms.load(directory / runs.STATION_TERMS)
    return {
        "rows": len(rows),
        "quakes": len(quakes),
        "first_year": int(years.min()),
        "last_year": int(years.max()),
        "stations": int((terms.weight > 0).sum()),
        # Whole quakes are left out, so none has rows on both sides.
        "validation_quakes": (
            len(np.unique(data.row_quake[train])) - len(quakes)
        ),
        "excluded": "validation quakes of the training rows",
    }


def _compare(
    data: dataset.Dataset,
    predicted: runs.Predictions,
    values: metrics.HurdleValues,
    other: Profile,
    other_predicted: runs.Predictions,
) -> _Json:
    """Compares the displays of two models on the same test rows.

    Each model is displayed at offset 0 with the hurdle values of its own
    profile.

    Args:
        data: The dataset.
        predicted: The predictions of the model measured.
        values: The hurdle values of the model measured.
        other: The profile of the model it is compared with.
        other_predicted: The predictions of that model, of the same test
            rows.

    Returns:
        The name, model identifier, and hurdle values of other, and the
        paired comparison of each of runs.GROUPS under "groups". Under
        "regions", for each of dataset.REGIONS with test rows, the number of
        quakes and felt rows, the felt RMSE, ETS, and frequency bias of each
        model, and their paired comparison.

    Raises:
        FinalRunError: The hurdle values of other are not chosen.
    """
    other_values = _chosen(other)
    rows = predicted.test_rows
    quakes = data.row_quake[rows]
    felt = data.felt[rows]
    observed = data.observed[rows]
    weight = data.weight[rows]
    shown = metrics.display(
        predicted.test_probability, predicted.test_regression, values
    )
    other_shown = metrics.display(
        other_predicted.test_probability,
        other_predicted.test_regression,
        other_values,
    )

    def paired(chosen: npt.NDArray[np.bool_]) -> _Json | None:
        """Returns the paired comparison of the chosen rows, None without one.

        Its top_quake is the ID of the quake, not the index in the dataset.
        """
        comparison = metrics.paired_comparison(
            quakes[chosen],
            felt[chosen],
            observed[chosen],
            weight[chosen],
            shown[chosen],
            other_shown[chosen],
        )
        if comparison is None:
            return None
        paired_values = dataclasses.asdict(comparison)
        paired_values["top_quake"] = str(data.quake_id[comparison.top_quake])
        return paired_values

    groups = {
        group: paired(chosen[data.row_station[rows]])
        for group, chosen in runs.groups(data).items()
    }
    regions: _Json = {}
    for region in dataset.REGIONS:
        chosen = data.quake_region[quakes] == region
        if not chosen.any():
            continue
        measured, other_measured = (
            metrics.summarize(
                quakes[chosen],
                felt[chosen],
                observed[chosen],
                weight[chosen],
                model.test_probability[chosen],
                model.test_regression[chosen],
                model_values,
            )
            for model, model_values in (
                (predicted, values),
                (other_predicted, other_values),
            )
        )
        regions[region] = {
            "quakes": measured["quakes"],
            "felt_rows": measured["felt_rows"],
            "felt_rmse": measured["felt_rmse"],
            "other_felt_rmse": other_measured["felt_rmse"],
            "ets": measured["ets"],
            "other_ets": other_measured["ets"],
            "frequency_bias": metrics.frequency_bias(
                felt[chosen], shown[chosen], weight[chosen]
            ),
            "other_frequency_bias": metrics.frequency_bias(
                felt[chosen], other_shown[chosen], weight[chosen]
            ),
            "paired": paired(chosen),
        }
    return {
        "with": other.name,
        "model_id": other.model_id,
        "hurdle": dataclasses.asdict(other_values),
        "groups": groups,
        "regions": regions,
    }


def _breakdown(
    data: dataset.Dataset,
    table: selection.ArvTable,
    predicted: runs.Predictions,
    values: metrics.HurdleValues,
    threads: int,
) -> _Json:
    """Breaks the displays of all stations down by depth, Mj, and distance.

    Args:
        data: The dataset.
        table: The ARV table, for the distances.
        predicted: The predictions of the test rows.
        values: The hurdle values of the displays.
        threads: The number of threads computing the distances.

    Returns:
        The rows of metrics.breakdown under the name of each key: depth,
        magnitude, and distance.
    """
    rows = predicted.test_rows
    quakes = data.row_quake[rows]
    shown = metrics.display(
        predicted.test_probability, predicted.test_regression, values
    )
    keys = {
        "depth": (data.quake_depth[quakes], metrics.DEPTH_EDGES),
        "magnitude": (data.quake_magnitude[quakes], metrics.MAGNITUDE_EDGES),
        "distance": (
            runs.distances(data, table, rows, threads=threads),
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
    """Returns the results as Markdown tables."""
    model_id = results["model_id"]
    lines = [
        "# Final evaluation on 2020 to 2024",
        "",
        f"Model: {model_id}",
        "",
    ]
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
    if "previous_rmse" in results:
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
    if "comparison" in results:
        lines += _comparison_markdown(results["comparison"])
    return "\n".join(lines)


def _comparison_markdown(comparison: _Json) -> list[str]:
    """Returns the tables of a comparison with another model.

    Args:
        comparison: The "comparison" of the results, which may hold None for
            what cannot be computed.
    """
    name = comparison["with"]
    lines = [f"## Compared with {name}", ""]
    lines += runs.markdown_table(
        ("Stations", *_labels(_PAIRED_GROUP_KEYS)),
        [
            (group, *_cells(paired, _PAIRED_GROUP_KEYS))
            for group, paired in comparison["groups"].items()
        ],
    )
    lines += ["## Regions", ""]
    lines += runs.markdown_table(
        ("Region", *_REGION_COLUMNS, *_labels(_PAIRED_REGION_KEYS)),
        [
            (
                region,
                *(measured[key] for key in _REGION_COLUMNS),
                *_cells(measured["paired"], _PAIRED_REGION_KEYS),
            )
            for region, measured in comparison["regions"].items()
        ],
    )
    return lines


def _labels(keys: Sequence[str]) -> tuple[str, ...]:
    """Returns the column of each cell that _cells gives for keys."""
    labels: list[str] = []
    for key in keys:
        if key.endswith("_interval"):
            labels.append(key.replace("interval", "low"))
            labels.append(key.replace("interval", "high"))
        else:
            labels.append(key)
    return tuple(labels)


def _cells(paired: _Json | None, keys: Sequence[str]) -> tuple[object, ...]:
    """Returns the cells of a paired comparison, None where not computed.

    Args:
        paired: The paired comparison, None if it could not be made.
        keys: The measures to show, from _PAIRED_GROUP_KEYS.
    """
    cells: list[object] = []
    for key in keys:
        interval = key.endswith("_interval")
        value = None if paired is None else paired[key]
        if interval:
            cells += (None, None) if value is None else value
        else:
            cells.append(value)
    return tuple(cells)


if __name__ == "__main__":
    sys.exit(main())
