# Copyright 2026 oruponu
# SPDX-License-Identifier: MIT
"""Trains the settings to choose from on the year split and measures them.

run trains each variant of the hurdle settings on the year split of the rows
whose station is in the ARV table, without the suspicious unfelt rows of
shallow quakes, and writes the files of runs.Trainer. A variant is trained
again unless its files are there and its inputs are the same, and always while
the repository has changes.
Nothing after selection.LAST_YEAR is trained on or predicted.

report checks that each variant was trained from the inputs of now: the
files, the training rows, the version of shindo_est, the settings of
VARIANTS, and whether the station term was used. It then measures each variant
on the stations trained on, the held-out stations, and all stations with the
previous hurdle values, and compares it with REFERENCE. From the test rows of
all stations it chooses the threshold and the logit per intensity of each
variant's classifier.

With --station-term, run trains on the station term in place of log ARV, and
report fails if a variant was not trained so. Without --out, both then use
STATION_TERM_OUT instead of DEFAULT_OUT, and without --arv,
arv.UNIFORM_TABLE instead of arv.DEFAULT_TABLE.

Usage:
    python -m training.tuning run [--dataset PATH] [--arv PATH] [--out DIR]
        [--variant NAME ...] [--station-term]
    python -m training.tuning report [--dataset PATH] [--arv PATH]
        [--out DIR] [--station-term]
"""

import argparse
from collections.abc import Mapping, Sequence
import dataclasses
import hashlib
import json
import logging
import pathlib
import subprocess
import sys
from typing import Any

import numpy as np
import numpy.typing as npt

import shindo_est
from training import arv
from training import dataset
from training import evaluate
from training import features
from training import hurdle
from training import runs
from training import selection
from training import sources

DEFAULT_OUT = features.REPOSITORY / "training" / "data" / "tuning"
# The default with --station-term, so that run never trains over the variants
# in DEFAULT_OUT.
STATION_TERM_OUT = DEFAULT_OUT.with_name("tuning-station-term")
BASELINE = "baseline"
REFERENCE = "guard"
RESULTS_JSON = "results.json"
RESULTS_MARKDOWN = "results.md"

# The leaf output limit of the guarded classifiers, so that one tree moves
# the logit by at most learning_rate times it, and the rounds of the long
# variants, which early stopping rather than the limit ends.
_MAX_DELTA_STEP = 20.0
_LONG_ROUNDS = 10_000

VARIANTS: Mapping[str, hurdle.Settings] = {
    BASELINE: hurdle.Settings(),
    REFERENCE: hurdle.Settings(max_delta_step=_MAX_DELTA_STEP),
    "guard-long": hurdle.Settings(
        max_delta_step=_MAX_DELTA_STEP, max_rounds=_LONG_ROUNDS
    ),
    "guard-weighted": hurdle.Settings(
        max_delta_step=_MAX_DELTA_STEP, weighted_regression=True
    ),
    "guard-long-weighted": hurdle.Settings(
        max_delta_step=_MAX_DELTA_STEP,
        max_rounds=_LONG_ROUNDS,
        weighted_regression=True,
    ),
    "long": hurdle.Settings(max_rounds=_LONG_ROUNDS),
    "weighted": hurdle.Settings(weighted_regression=True),
    "long-weighted": hurdle.Settings(
        max_rounds=_LONG_ROUNDS, weighted_regression=True
    ),
}
DEFAULT_VARIANTS = (
    BASELINE,
    REFERENCE,
    "guard-long",
    "guard-weighted",
    "guard-long-weighted",
)

# The trees of a synthetic forest and its median time to predict 4,400
# stations on a PC, to which the time of a model is taken as proportional.
_MEASURED_TREES = 6600
_MEASURED_MILLISECONDS = 95.0

# The measures in the Markdown table of a group, and where each one is.
_COLUMNS = (
    ("summary", "felt_rows"),
    ("summary", "felt_bias"),
    ("summary", "felt_rmse"),
    ("summary", "strong4_rmse"),
    ("summary", "strong5_capture"),
    ("summary", "ets"),
    ("summary", "weak_over_class"),
    ("summary", "calibration_total"),
    ("max", "max_bias"),
    ("max", "max_rmse"),
    ("max", "max_under_class"),
)
# The characters of a commit shown in the Markdown table of the settings.
_SHORT_COMMIT = 7
# The columns of the Markdown table of the logit slopes of a variant.
_SLOPE_COLUMNS = ("low", "high", "weight", "felt", "above", "slope")

_logger = logging.getLogger(__name__)

type _Json = dict[str, Any]


def split(data: dataset.Dataset, table: selection.ArvTable) -> selection.Split:
    """Returns the year split of selection.rows.

    Args:
        data: The dataset.
        table: The ARV table.

    Returns:
        The split that trains on the rows of selection.TRAINING_YEARS at the
        stations not held out and measures the rows of selection.TEST_YEARS
        at every station.
    """
    return selection.splits(data, selection.rows(data, table))[0]


def run(
    dataset_path: pathlib.Path,
    arv_path: pathlib.Path,
    out_directory: pathlib.Path,
    *,
    variants: Sequence[str] = DEFAULT_VARIANTS,
    threads: int = 16,
    station_term: bool = False,
) -> None:
    """Trains and predicts each variant on the year split.

    Writes runs.FILES to out_directory/<variant>. With station_term, the
    station term replaces log ARV in the features, and runs.STATION_TERMS is
    written too. Give it a directory of its own, such as STATION_TERM_OUT, as
    report reads one kind of variant.

    Args:
        dataset_path: The dataset written by training.dataset.
        arv_path: The ARV table written by training.arv.
        out_directory: The directory to write to.
        variants: The names of the variants to train, from VARIANTS.
        threads: The number of threads computing features.
        station_term: Whether to train on the station term.

    Raises:
        features.StaleExtensionError: The installed extension is out of
            date. Nothing is written then.
        ValueError: A variant is unknown, or a file cannot be read as a
            dataset or an ARV table.
        subprocess.CalledProcessError: git cannot tell the commit of the
            repository.
        OSError: A file cannot be read or written.
    """
    features.check_extension()
    unknown = [name for name in variants if name not in VARIANTS]
    if unknown:
        raise ValueError(
            f"unknown variants {unknown}; known: {list(VARIANTS)}"
        )
    data = dataset.Dataset.load(dataset_path)
    table = arv.read_table(arv_path)
    year = split(data, table)
    trainer = runs.Trainer(
        data,
        table,
        features.read_slabs(),
        threads,
        selection.stations_with_arv(data, table),
        station_term=station_term,
    )
    head, dirty = runs.revision()
    common = {
        "dataset": sources.file_sha256(dataset_path),
        "arv": sources.file_sha256(arv_path),
        "slabs": [sources.file_sha256(path) for path in features.SLAB_GRIDS],
        "shindo_est": shindo_est.__version__,
        "head": head,
        "dirty": dirty,
        "split": year.name,
        "train_rows_sha256": _rows_digest(year.train),
    }
    # A name given twice is trained once.
    for name in dict.fromkeys(variants):
        settings = VARIANTS[name]
        directory = out_directory / name
        inputs = {
            **common,
            "variant": name,
            "parameters": settings.parameters(),
        }
        if station_term:
            inputs["station_term"] = True
        if not dirty and runs.complete(
            directory, inputs, station_term=station_term
        ):
            _logger.info("%s: trained already", name)
            continue
        _logger.info("%s: training", name)
        trainer.train(year, settings, directory, inputs)


def report(
    out_directory: pathlib.Path,
    dataset_path: pathlib.Path,
    arv_path: pathlib.Path,
    *,
    threads: int = 16,
    station_term: bool = False,
) -> str:
    """Measures the trained variants and chooses their hurdle values.

    Every trained variant is measured on each of runs.GROUPS of stations
    with evaluate.PREVIOUS, and its RMSE over the felt rows with an
    instrumental intensity and its ETS are compared with those of
    REFERENCE. The threshold and the logit per intensity are chosen by the
    rules of training.evaluate from the test rows of all stations; the logit
    per intensity is None when no bin of the logit slopes has one.

    Args:
        out_directory: The directory run wrote to. RESULTS_JSON and
            RESULTS_MARKDOWN are written there.
        dataset_path: The dataset given to run.
        arv_path: The ARV table given to run.
        threads: The number of threads computing the epicentral distances.
        station_term: Whether the variants were trained on the station term.

    Returns:
        The Markdown written to RESULTS_MARKDOWN.

    Raises:
        features.StaleExtensionError: The installed extension is out of
            date, so the epicentral distances cannot be computed.
        ValueError: Nothing has been trained, a file cannot be read as a
            dataset or an ARV table, a variant was not trained from the
            inputs of now (the files, the training rows, the version of
            shindo_est, the settings of VARIANTS, and station_term), its
            predictions are not of the test rows and the candidates of the
            split, or its threshold cannot be chosen.
        OSError: A file cannot be read or written.
    """
    data = dataset.Dataset.load(dataset_path)
    table = arv.read_table(arv_path)
    digests = {
        "dataset": sources.file_sha256(dataset_path),
        "arv": sources.file_sha256(arv_path),
    }
    directories = {
        name: out_directory / name
        for name in VARIANTS
        if (out_directory / name / runs.RECORD).exists()
    }
    if not directories:
        raise ValueError(f"{out_directory}: no variant has been trained")
    year = split(data, table)
    candidates = selection.candidates(
        data, year.test, selection.stations_with_arv(data, table)
    )
    slab_digests = [
        sources.file_sha256(path) for path in features.SLAB_GRIDS
    ]
    train_digest = _rows_digest(year.train)
    records = {
        name: _record(
            directory, name, slab_digests, train_digest, station_term
        )
        for name, directory in directories.items()
    }
    epi = runs.distances(
        data, table, np.flatnonzero(year.test), threads=threads
    )
    groups = runs.groups(data)
    variants: _Json = {}
    errors: dict[str, dict[str, runs.Errors]] = {}
    for name, directory in directories.items():
        # One variant's predictions at a time, as the candidates of all of
        # them may not fit in memory together.
        predicted = runs.load(directory, digests, year, candidates)
        variants[name], errors[name] = _variant(
            data, records[name], predicted, groups, epi
        )
        del predicted
    results = {
        "variants": variants,
        "differences": _differences(variants, errors),
    }
    markdown = _markdown(results)
    (out_directory / RESULTS_JSON).write_text(
        json.dumps(results, indent=2) + "\n", encoding="ascii"
    )
    (out_directory / RESULTS_MARKDOWN).write_text(markdown, encoding="ascii")
    return markdown


def main(argv: Sequence[str] | None = None) -> int:
    """Runs the command line.

    Args:
        argv: The arguments after the program name. None reads sys.argv.

    Returns:
        The exit status: 0 on success, 1 when run or report raises one of the
        errors listed in their Raises sections.
    """
    parser = argparse.ArgumentParser(prog="python -m training.tuning")
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run", help="train and predict")
    report_parser = commands.add_parser("report", help="measure and choose")
    for command in (run_parser, report_parser):
        command.add_argument(
            "--dataset", type=pathlib.Path, default=dataset.DEFAULT_DATASET
        )
        command.add_argument("--arv", type=pathlib.Path)
        command.add_argument("--out", type=pathlib.Path)
        command.add_argument("--station-term", action="store_true")
    run_parser.add_argument(
        "--variant",
        action="extend",
        nargs="+",
        choices=list(VARIANTS),
    )
    arguments = parser.parse_args(argv)
    if arguments.out is None:
        arguments.out = (
            STATION_TERM_OUT if arguments.station_term else DEFAULT_OUT
        )
    if arguments.arv is None:
        arguments.arv = (
            arv.UNIFORM_TABLE if arguments.station_term else arv.DEFAULT_TABLE
        )
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        if arguments.command == "run":
            run(
                arguments.dataset,
                arguments.arv,
                arguments.out,
                variants=arguments.variant or DEFAULT_VARIANTS,
                station_term=arguments.station_term,
            )
        else:
            markdown = report(
                arguments.out,
                arguments.dataset,
                arguments.arv,
                station_term=arguments.station_term,
            )
            print(markdown, end="")
    except (
        features.StaleExtensionError,
        ValueError,
        subprocess.CalledProcessError,
        OSError,
    ) as error:
        _logger.error("%s", error)
        return 1
    return 0


def _record(
    directory: pathlib.Path,
    name: str,
    slab_digests: Sequence[str],
    train_digest: str,
    station_term: bool,
) -> _Json:
    """Reads the record of a variant and checks what it was trained with.

    Args:
        directory: The directory run wrote the variant to.
        name: The name of the variant in VARIANTS.
        slab_digests: The SHA-256 of each of features.SLAB_GRIDS now, in
            their order.
        train_digest: The digest of the training rows of the split now.
        station_term: Whether the variant should be trained on the station
            term. A record without the key was trained without it.

    Returns:
        The record, read from runs.RECORD in directory.

    Raises:
        ValueError: The record names other slab grids than those of
            slab_digests, other training rows than those of train_digest,
            another version of shindo_est, another variant, other settings
            than VARIANTS gives it now, or another station_term.
    """
    record: _Json = json.loads(
        (directory / runs.RECORD).read_text(encoding="ascii")
    )
    expected = {
        "slabs": list(slab_digests),
        "train_rows_sha256": train_digest,
        "shindo_est": shindo_est.__version__,
        "variant": name,
        "parameters": VARIANTS[name].parameters(),
    }
    inputs = record["inputs"]
    changed = [
        key for key, value in expected.items() if inputs.get(key) != value
    ]
    if inputs.get("station_term", False) != station_term:
        changed.append("station_term")
    if changed:
        names = ", ".join(changed)
        raise ValueError(f"{directory}: trained with other {names}")
    return record


def _rows_digest(chosen: npt.NDArray[np.bool_]) -> str:
    """Returns the SHA-256 of the chosen row indices as little-endian int64."""
    indices = np.flatnonzero(chosen).astype("<i8")
    return hashlib.sha256(indices.tobytes()).hexdigest()


def _variant(
    data: dataset.Dataset,
    record: _Json,
    predicted: runs.Predictions,
    groups: Mapping[str, npt.NDArray[np.bool_]],
    epi: npt.NDArray[np.float64],
) -> tuple[_Json, dict[str, runs.Errors]]:
    """Measures one variant on each group and chooses its hurdle values.

    Args:
        data: The dataset.
        record: The record of the variant, checked by _record.
        predicted: The predictions of the variant.
        groups: Whether each station is in each of runs.GROUPS.
        epi: The epicentral distance of each of predicted.test_rows, in
            their order.

    Returns:
        A tuple (variant, errors) of the variant's entry in RESULTS_JSON and
        the Errors of each group.
    """
    measured: _Json = {}
    errors: dict[str, runs.Errors] = {}
    for group, chosen in groups.items():
        measured[group], errors[group] = runs.measure(data, predicted, chosen)
    variant = {
        "head": record["inputs"]["head"],
        "dirty": record["inputs"]["dirty"],
        "settings": record["settings"],
        "trees": record["trees"],
        "seconds": record["seconds"],
        "expected_milliseconds": _expected_milliseconds(record["trees"]),
        "groups": measured,
        "hurdle": _hurdle(data, predicted, epi),
    }
    return variant, errors


def _hurdle(
    data: dataset.Dataset,
    predicted: runs.Predictions,
    epi: npt.NDArray[np.float64],
) -> _Json:
    """Chooses the hurdle values from the test rows of all stations.

    The logit per intensity is None when no bin of the logit slopes has one.
    """
    test_rows = predicted.test_rows
    felt = data.felt[test_rows]
    weight = data.weight[test_rows]
    probability = predicted.test_probability
    sweep = evaluate.sweep_thresholds(felt, weight, probability, epi)
    slopes = evaluate.logit_slopes(
        felt, data.observed[test_rows], weight, probability
    )
    sloped = any(part.slope is not None for part in slopes)
    return {
        "threshold": evaluate.choose_threshold(sweep),
        "logit_slope": evaluate.choose_logit_slope(slopes) if sloped else None,
        "sweep": [dataclasses.asdict(score) for score in sweep],
        "slopes": [dataclasses.asdict(part) for part in slopes],
    }


def _expected_milliseconds(trees: Mapping[str, int]) -> float:
    """Returns the expected time to predict 4,400 stations."""
    return sum(trees.values()) / _MEASURED_TREES * _MEASURED_MILLISECONDS


def _differences(
    variants: _Json, errors: Mapping[str, Mapping[str, runs.Errors]]
) -> _Json:
    """Compares each other variant with REFERENCE on each group.

    A group holds no comparison when REFERENCE has not been trained.
    """
    if REFERENCE not in variants:
        return {group: {} for group in runs.GROUPS}
    reference = variants[REFERENCE]["groups"]
    differences = {}
    for group in runs.GROUPS:
        differences[group] = {
            f"{name} - {REFERENCE}": _difference(
                errors[name][group],
                errors[REFERENCE][group],
                variant["groups"][group],
                reference[group],
            )
            for name, variant in variants.items()
            if name != REFERENCE
        }
    return differences


def _difference(
    errors: runs.Errors,
    reference_errors: runs.Errors,
    measured: _Json,
    reference: _Json,
) -> _Json:
    """Returns the RMSE and ETS differences of a variant from REFERENCE.

    Args:
        errors: The Errors of the variant on one group.
        reference_errors: The Errors of REFERENCE on the same rows, in the
            same order.
        measured: The measures of the variant on the group.
        reference: The measures of REFERENCE on the group.
    """
    ets = measured["summary"]["ets"]
    reference_ets = reference["summary"]["ets"]
    known = ets is not None and reference_ets is not None
    return {
        "rmse": runs.difference(errors, reference_errors),
        "ets": ets - reference_ets if known else None,
    }


def _markdown(results: _Json) -> str:
    """Returns the variants, their differences, and hurdle values as tables."""
    variants = results["variants"]
    lines = ["# Settings to choose from", ""]
    lines += _settings_table(variants)
    for group in runs.GROUPS:
        lines += [f"## Stations {group}", ""]
        lines += _measures_table(variants, group)
    lines += [f"## Differences from {REFERENCE}", ""]
    lines += _differences_table(results["differences"])
    lines += ["## Hurdle values", ""]
    lines += _hurdle_tables(variants)
    return "\n".join(lines)


def _settings_table(variants: _Json) -> list[str]:
    """Returns the commit, settings, trees, and times of each variant."""
    return runs.markdown_table(
        (
            "Variant",
            "Commit",
            "max_delta_step",
            "max_rounds",
            "weighted_regression",
            "Classifier trees",
            "Regressor trees",
            "Expected ms (4,400 stations)",
            "Training s",
        ),
        [
            (
                name,
                _commit(variant),
                variant["settings"]["max_delta_step"],
                variant["settings"]["max_rounds"],
                variant["settings"]["weighted_regression"],
                variant["trees"]["classifier"],
                variant["trees"]["regressor"],
                variant["expected_milliseconds"],
                variant["seconds"],
            )
            for name, variant in variants.items()
        ],
    )


def _commit(variant: _Json) -> str:
    """Returns a variant's short commit, with -dirty for uncommitted changes."""
    short: str = variant["head"][:_SHORT_COMMIT]
    return f"{short}-dirty" if variant["dirty"] else short


def _measures_table(variants: _Json, group: str) -> list[str]:
    """Returns the measures of each variant on one group as a table."""
    body: list[tuple[object, ...]] = []
    for name, variant in variants.items():
        measured = variant["groups"][group]
        body.append((name, *(measured[part][key] for part, key in _COLUMNS)))
    header = ("Variant", *(key for _, key in _COLUMNS))
    return runs.markdown_table(header, body)


def _differences_table(differences: _Json) -> list[str]:
    """Returns the differences from REFERENCE on each group as a table."""
    body: list[tuple[object, ...]] = []
    for group in runs.GROUPS:
        for name, compared in differences[group].items():
            rmse = compared["rmse"]
            interval = [
                None if rmse is None else rmse[key] for key in runs.INTERVAL
            ]
            body.append((name, group, *interval, compared["ets"]))
    return runs.markdown_table(
        (
            "Comparison",
            "Stations",
            "RMSE difference",
            "2.5%",
            "97.5%",
            "ETS difference",
        ),
        body,
    )


def _hurdle_tables(variants: _Json) -> list[str]:
    """Returns the hurdle values, sweeps, and logit slopes as tables."""
    lines = runs.markdown_table(
        ("Variant", "Threshold", "Logit slope"),
        [
            (
                name,
                variant["hurdle"]["threshold"],
                variant["hurdle"]["logit_slope"],
            )
            for name, variant in variants.items()
        ],
    )
    distances = _distance_labels()
    for name, variant in variants.items():
        lines += [f"### Threshold sweep of {name}", ""]
        lines += runs.markdown_table(
            ("Threshold", "ETS", "FB", *(f"FB {label}" for label in distances)),
            [
                (
                    score["threshold"],
                    score["ets"],
                    score["frequency_bias"],
                    *score["frequency_bias_by_distance"],
                )
                for score in variant["hurdle"]["sweep"]
            ],
        )
        lines += [f"### Logit slopes of {name}", ""]
        lines += runs.markdown_table(
            _SLOPE_COLUMNS,
            [
                tuple(part[key] for key in _SLOPE_COLUMNS)
                for part in variant["hurdle"]["slopes"]
            ],
        )
    return lines


def _distance_labels() -> list[str]:
    """Returns the label of each distance bin of evaluate.DISTANCE_EDGES."""
    edges = [f"{edge:g}" for edge in evaluate.DISTANCE_EDGES]
    return [
        f"< {edges[0]} km",
        *(f"{low}-{high} km" for low, high in zip(edges, edges[1:])),
        f">= {edges[-1]} km",
    ]


if __name__ == "__main__":
    sys.exit(main())
