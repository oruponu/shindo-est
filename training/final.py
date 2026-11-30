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

Usage:
    python -m training.final evaluate [--dataset PATH] [--arv PATH]
        [--out DIR]
"""

import argparse
from collections.abc import Mapping, Sequence
import dataclasses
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
OFFSETS = (0.0, 0.2)
DEFAULT_OUT = features.REPOSITORY / "training" / "data" / "final"
EVALUATION = "evaluation"
RESULTS_JSON = "results.json"
RESULTS_MARKDOWN = "results.md"
# The RMSE over the felt rows of 2020 to 2024 of the previous model, on all
# stations and on the held-out ones, shown beside the results for reference.
PREVIOUS_RMSE: Mapping[str, float] = {"all": 0.443, "held_out": 0.504}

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

_logger = logging.getLogger(__name__)

type _Json = dict[str, Any]


class FinalRunError(Exception):
    """The final evaluation may not run in the present state."""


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
    head, dirty = runs.revision()
    if dirty:
        raise FinalRunError(
            "the repository has changes; commit them first, so that the"
            " record names the code that made the evaluation"
        )
    directory = out_directory / EVALUATION
    digests, inputs = _inputs(dataset_path, arv_path, head)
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


def main(argv: Sequence[str] | None = None) -> int:
    """Runs the command line.

    Args:
        argv: The arguments after the program name. None reads sys.argv.

    Returns:
        The exit status: 0 on success, 1 when evaluate raises one of the
        errors listed in its Raises section.
    """
    parser = argparse.ArgumentParser(prog="python -m training.final")
    commands = parser.add_subparsers(dest="command", required=True)
    evaluate_parser = commands.add_parser(
        "evaluate", help="train once and measure 2020 to 2024"
    )
    evaluate_parser.add_argument(
        "--dataset", type=pathlib.Path, default=dataset.DEFAULT_DATASET
    )
    evaluate_parser.add_argument(
        "--arv", type=pathlib.Path, default=arv.DEFAULT_TABLE
    )
    evaluate_parser.add_argument(
        "--out", type=pathlib.Path, default=DEFAULT_OUT
    )
    arguments = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        evaluate(arguments.dataset, arguments.arv, arguments.out)
        markdown = (arguments.out / EVALUATION / RESULTS_MARKDOWN).read_text(
            encoding="ascii"
        )
    except (
        features.StaleExtensionError,
        FinalRunError,
        ValueError,
        subprocess.CalledProcessError,
        OSError,
    ) as error:
        _logger.error("%s", error)
        return 1
    print(markdown, end="")
    return 0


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
    recorded = record.get("inputs", {}) if isinstance(record, dict) else {}
    changed = [
        key for key, value in inputs.items() if recorded.get(key) != value
    ]
    if changed:
        keys = ", ".join(changed)
        raise FinalRunError(
            f"{directory} was made from other {keys}; the quakes from 2020"
            f" on are measured once, so remove {directory} to measure again"
        )
    missing = [name for name in runs.FILES if not (directory / name).exists()]
    files = ", ".join(missing)
    raise FinalRunError(
        f"{directory} misses {files} of an evaluation from the same inputs;"
        f" remove {directory} to evaluate again"
    )


def _report(
    directory: pathlib.Path,
    data: dataset.Dataset,
    table: selection.ArvTable,
    predicted: runs.Predictions,
    record: _Json,
    threads: int,
) -> None:
    """Measures the predictions and writes RESULTS_JSON and RESULTS_MARKDOWN."""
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
    """Breaks the displays of all stations down by depth, Mj, and distance."""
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
