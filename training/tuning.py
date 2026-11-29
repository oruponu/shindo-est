# Copyright 2026 oruponu
# SPDX-License-Identifier: MIT
"""Trains the settings to choose from on the year split and measures them.

run trains each variant of the hurdle settings on the year split of the rows
whose station has an ARV from the Cabinet Office, without the suspicious
unfelt rows of shallow quakes, and writes the files of runs.Trainer. As in
training.compare_arv, a variant is trained again unless its files are there
and its inputs are the same, and always while the repository has changes.
Nothing after selection.LAST_YEAR is trained on or predicted.

report checks that each variant was trained from the inputs of now: the
files, the training rows, the version of shindo_est, the case, and the
settings of VARIANTS. It then measures each variant on the stations trained
on, the held-out stations, and all stations with the previous hurdle values,
and compares it with REFERENCE. From the test rows of all stations it
chooses the threshold and the logit per intensity of each variant's
classifier.

Usage:
    python -m training.tuning run [--dataset PATH] [--arv PATH] [--out DIR]
        [--variant NAME ...]
    python -m training.tuning report [--dataset PATH] [--arv PATH]
        [--out DIR]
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

SOURCES = ("cabinet_office",)
CASE = "cabinet_office"
DEFAULT_OUT = features.REPOSITORY / "training" / "data" / "tuning"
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


def rows(
    data: dataset.Dataset, table: selection.ArvTable
) -> npt.NDArray[np.bool_]:
    """Returns the rows that choosing may use.

    Args:
        data: The dataset.
        table: The ARV table.

    Returns:
        The rows of selection.rows whose station has an ARV from SOURCES,
        without the suspicious rows of shallow quakes.
    """
    return selection.rows(data, table, sources=SOURCES, keep_suspicious=False)


def split(data: dataset.Dataset, table: selection.ArvTable) -> selection.Split:
    """Returns the year split of rows.

    Args:
        data: The dataset.
        table: The ARV table.

    Returns:
        The split that trains on the rows of selection.TRAINING_YEARS at the
        stations not held out and measures the rows of selection.TEST_YEARS
        at every station.
    """
    return selection.splits(data, rows(data, table))[0]


def run(
    dataset_path: pathlib.Path,
    arv_path: pathlib.Path,
    out_directory: pathlib.Path,
    *,
    variants: Sequence[str] = DEFAULT_VARIANTS,
    threads: int = 16,
) -> None:
    """Trains and predicts each variant on the year split.

    Writes runs.FILES to out_directory/<variant>.

    Args:
        dataset_path: The dataset written by training.dataset.
        arv_path: The ARV table written by training.arv.
        out_directory: The directory to write to.
        variants: The names of the variants to train, from VARIANTS.
        threads: The number of threads computing features.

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
        selection.stations_with_arv(data, table, SOURCES),
    )
    head, dirty = runs.revision()
    common = {
        "dataset": sources.file_sha256(dataset_path),
        "arv": sources.file_sha256(arv_path),
        "slabs": [sources.file_sha256(path) for path in features.SLAB_GRIDS],
        "shindo_est": shindo_est.__version__,
        "head": head,
        "dirty": dirty,
        "case": CASE,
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
        if not dirty and runs.complete(directory, inputs):
            _logger.info("%s: trained already", name)
            continue
        _logger.info("%s: training", name)
        trainer.train(CASE, year, settings, directory, inputs)


def report(
    out_directory: pathlib.Path,
    dataset_path: pathlib.Path,
    arv_path: pathlib.Path,
    *,
    threads: int = 16,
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

    Returns:
        The Markdown written to RESULTS_MARKDOWN.

    Raises:
        features.StaleExtensionError: The installed extension is out of
            date, so the epicentral distances cannot be computed.
        ValueError: Nothing has been trained, a file cannot be read as a
            dataset or an ARV table, a variant was not trained from the
            inputs of now (the files, the training rows, the version of
            shindo_est, the case, and the settings of VARIANTS), its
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
        data, year.test, selection.stations_with_arv(data, table, SOURCES)
    )
    slab_digests = [
        sources.file_sha256(path) for path in features.SLAB_GRIDS
    ]
    train_digest = _rows_digest(year.train)
    records = {
        name: _record(directory, name, slab_digests, train_digest)
        for name, directory in directories.items()
    }
    epi = _distances(data, table, year.test, threads)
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
        command.add_argument(
            "--arv", type=pathlib.Path, default=arv.DEFAULT_TABLE
        )
        command.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    run_parser.add_argument(
        "--variant",
        action="extend",
        nargs="+",
        choices=list(VARIANTS),
    )
    arguments = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        if arguments.command == "run":
            run(
                arguments.dataset,
                arguments.arv,
                arguments.out,
                variants=arguments.variant or DEFAULT_VARIANTS,
            )
        else:
            markdown = report(arguments.out, arguments.dataset, arguments.arv)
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


def _distances(
    data: dataset.Dataset,
    table: selection.ArvTable,
    test: npt.NDArray[np.bool_],
    threads: int,
) -> npt.NDArray[np.float64]:
    """Returns the epicentral distance of each test row in kilometers."""
    test_rows = np.flatnonzero(test)
    values, names = selection.feature_matrix(
        data,
        data.row_quake[test_rows],
        data.row_station[test_rows],
        table,
        CASE,
        features.read_slabs(),
        threads=threads,
    )
    return values[:, names.index("epi")].astype(np.float64)


def _record(
    directory: pathlib.Path,
    name: str,
    slab_digests: Sequence[str],
    train_digest: str,
) -> _Json:
    """Reads the record of a variant and checks what it was trained with.

    Args:
        directory: The directory run wrote the variant to.
        name: The name of the variant in VARIANTS.
        slab_digests: The SHA-256 of each of features.SLAB_GRIDS now, in
            their order.
        train_digest: The digest of the training rows of the split now.

    Raises:
        ValueError: The record names other slab grids than those of
            slab_digests, other training rows than those of train_digest,
            another version of shindo_est, another case than CASE, another
            variant, or other settings than VARIANTS gives it now.
    """
    record: _Json = json.loads(
        (directory / runs.RECORD).read_text(encoding="ascii")
    )
    expected = {
        "slabs": list(slab_digests),
        "train_rows_sha256": train_digest,
        "shindo_est": shindo_est.__version__,
        "case": CASE,
        "variant": name,
        "parameters": VARIANTS[name].parameters(),
    }
    inputs = record["inputs"]
    changed = [
        key for key, value in expected.items() if inputs.get(key) != value
    ]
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
    return {
        group: {
            f"{name} - {REFERENCE}": _difference(
                errors[name][group],
                errors[REFERENCE][group],
                variant["groups"][group],
                reference[group],
            )
            for name, variant in variants.items()
            if name != REFERENCE
        }
        for group in runs.GROUPS
    }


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
    return _table(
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
    return _table(("Variant", *(key for _, key in _COLUMNS)), body)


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
    return _table(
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
    lines = _table(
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
        lines += _table(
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
        lines += _table(
            _SLOPE_COLUMNS,
            [
                tuple(part[key] for key in _SLOPE_COLUMNS)
                for part in variant["hurdle"]["slopes"]
            ],
        )
    return lines


def _table(
    header: Sequence[str], body: Sequence[Sequence[object]]
) -> list[str]:
    """Returns the lines of a Markdown table and a blank line after it."""
    rule = "---|" * len(header)
    lines = [_row(header), f"|{rule}"]
    for row in body:
        lines.append(_row([_cell(value) for value in row]))
    return [*lines, ""]


def _row(cells: Sequence[str]) -> str:
    """Returns one row of a Markdown table."""
    joined = " | ".join(cells)
    return f"| {joined} |"


def _distance_labels() -> list[str]:
    """Returns the label of each distance bin of evaluate.DISTANCE_EDGES."""
    edges = [f"{edge:g}" for edge in evaluate.DISTANCE_EDGES]
    return [
        f"< {edges[0]} km",
        *(f"{low}-{high} km" for low, high in zip(edges, edges[1:])),
        f">= {edges[-1]} km",
    ]


def _cell(value: object) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


if __name__ == "__main__":
    sys.exit(main())
