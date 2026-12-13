# Copyright 2026 oruponu
# SPDX-License-Identifier: MIT
"""Looks up the ARV of each station in the Cabinet Office's ground data.

The ARV is the amplification of peak ground velocity from the engineering
bedrock to the surface. The Cabinet Office's nationwide intensity increments
give it as 10 ** (increment / 1.72), rounded to three decimals, from the
increment one sigma below the mean. They are read from the ZIP file as
distributed, and each station takes the value of the 250 m mesh holding its
position. A value that is missing is left out instead of being filled in.

With --uniform, every station inside the first-order meshes gets an ARV of
1.0 instead, without the Cabinet Office's data. A model trained on that
table does not use the ARV.

Usage:
    python -m training.arv [--sums PATH] [--jma DIR] [--ground DIR]
        [--out PATH]
    python -m training.arv --uniform [--sums PATH] [--jma DIR] [--out PATH]
"""

import argparse
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
import contextlib
import dataclasses
import io
import logging
import math
import pathlib
import sys
from typing import IO
import zipfile

from training import bulletin
from training import features
from training import mesh
from training import sources

CABINET_OFFICE = "to250mr3japan.zip"
DEFAULT_GROUND_DIRECTORY = features.REPOSITORY / "training" / "data" / "ground"
DEFAULT_TABLE = features.REPOSITORY / "training" / "data" / "arv.csv"
UNIFORM_TABLE = features.REPOSITORY / "training" / "data" / "arv-uniform.csv"

_INCREMENT_PER_DECADE = 1.72
_DECIMALS = 3
_CODE_LENGTH = 10
_TABLE_HEADER = "number,arv"

_logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class Coverage:
    """How many stations have an ARV.

    Attributes:
        stations: Every station in code_p.dat.
        with_arv: The stations with an ARV.
    """

    stations: int
    with_arv: int


def read_cabinet_office(
    path: pathlib.Path, meshes: Collection[str]
) -> dict[str, float]:
    """Reads the ARV of some meshes from the Cabinet Office's increments.

    The CSV file, in CP932 as distributed, holds the quoted mesh code, the
    increment one sigma below the mean, the mean increment, the longitude,
    and the latitude.

    Args:
        path: The ZIP file holding the CSV file.
        meshes: The mesh codes to read.

    Returns:
        The ARV of each mesh in meshes whose increment is a finite number.

    Raises:
        ValueError: The ZIP file does not hold exactly one CSV file, the file
            cannot be decoded as CP932, or a mesh in meshes appears twice.
        zipfile.BadZipFile: The file is not a ZIP file.
        OSError: The file cannot be read.
    """
    wanted = set(meshes)
    table: dict[str, float] = {}
    seen: set[str] = set()
    with (
        _open_csv(path) as file,
        io.TextIOWrapper(file, encoding="cp932", newline="") as text,
    ):
        for line in text:
            if not line.startswith('"'):
                continue
            code = line[1 : 1 + _CODE_LENGTH]
            if code not in wanted:
                continue
            columns = line.rstrip("\r\n").split(",")
            if columns[0] != f'"{code}"':
                continue
            _see(seen, code, path)
            increment = _finite(columns[1]) if len(columns) > 1 else None
            if increment is not None:
                table[code] = round(
                    10 ** (increment / _INCREMENT_PER_DECADE), _DECIMALS
                )
    return table


def station_meshes(stations: Iterable[bulletin.Station]) -> dict[str, str]:
    """Finds the 250 m mesh holding each station.

    A station outside the first-order meshes, such as one whose position is
    written as zero, has no mesh and so no ARV. It is logged and left out.

    Args:
        stations: The stations.

    Returns:
        The mesh code of each station number, for the stations inside the
        first-order meshes.

    Raises:
        ValueError: Two stations have the same number.
    """
    meshes: dict[str, str] = {}
    numbers: set[str] = set()
    for station in stations:
        if station.number in numbers:
            raise ValueError(f"station {station.number} appears twice")
        numbers.add(station.number)
        try:
            meshes[station.number] = mesh.station_code(station)
        except ValueError as error:
            _logger.warning("station %s has no ARV: %s", station.number, error)
    return meshes


def station_arv(
    meshes: Mapping[str, str], table: Mapping[str, float]
) -> dict[str, float]:
    """Looks up the ARV of each station at its mesh.

    Args:
        meshes: The mesh code of each station number.
        table: The ARV of each mesh code.

    Returns:
        The ARV of each station number whose mesh is in table.
    """
    return {
        number: table[code]
        for number, code in meshes.items()
        if code in table
    }


def uniform_table(stations: Iterable[bulletin.Station]) -> dict[str, float]:
    """Gives every station inside the first-order meshes an ARV of 1.0.

    Args:
        stations: The stations.

    Returns:
        1.0 for each station number that station_meshes finds a mesh for.

    Raises:
        ValueError: Two stations have the same number.
    """
    return dict.fromkeys(station_meshes(stations), 1.0)


def write_table(path: pathlib.Path, table: Mapping[str, float]) -> None:
    """Writes the ARV of each station as CSV in the order of the numbers.

    Args:
        path: The CSV file.
        table: The ARV of each station number.

    Raises:
        OSError: The file cannot be written.
    """
    lines = [_TABLE_HEADER]
    lines += [f"{number},{table[number]!r}" for number in sorted(table)]
    path.write_text(
        "".join(f"{line}\n" for line in lines), encoding="ascii", newline=""
    )


def read_table(path: pathlib.Path) -> dict[str, float]:
    """Reads a table written by write_table.

    Args:
        path: The CSV file.

    Returns:
        The ARV of each station number.

    Raises:
        ValueError: The file is not a table of ARVs. The message names the
            line.
        OSError: The file cannot be read.
    """
    lines = path.read_text(encoding="ascii").splitlines()
    if not lines or lines[0] != _TABLE_HEADER:
        raise ValueError(f"{path}: the header is not {_TABLE_HEADER}")
    table: dict[str, float] = {}
    for number, line in enumerate(lines[1:], start=2):
        columns = line.split(",")
        if len(columns) != 2 or columns[0] in table:
            raise ValueError(f"{path}:{number}: not a new station and an ARV")
        try:
            table[columns[0]] = float(columns[1])
        except ValueError as error:
            raise ValueError(f"{path}:{number}: {error}") from error
    return table


def build(
    jma: pathlib.Path,
    ground: pathlib.Path,
    out: pathlib.Path,
    sums_path: pathlib.Path = sources.SHA256SUMS,
) -> Coverage:
    """Checks the sources, then writes the ARVs of every station.

    Args:
        jma: The directory holding code_p.zip.
        ground: The directory holding the Cabinet Office's file.
        out: The CSV file to write.
        sums_path: The SHA256SUMS file.

    Returns:
        How many stations have an ARV.

    Raises:
        sources.SourceError: A source fails its check.
        ValueError: A source cannot be read as expected.
        zipfile.BadZipFile: A source is not a ZIP file.
        OSError: A file cannot be read or written.
    """
    sums = sources.read_sums(sums_path)
    station_list = jma / "code_p.zip"
    cabinet_office_path = ground / CABINET_OFFICE
    for path in (station_list, cabinet_office_path):
        sources.verify(path, sums)
    stations = bulletin.read_stations(bulletin.read_zip(station_list))
    meshes = station_meshes(stations)
    table = station_arv(
        meshes, read_cabinet_office(cabinet_office_path, set(meshes.values()))
    )
    write_table(out, table)
    return Coverage(stations=len(stations), with_arv=len(table))


def build_uniform(
    jma: pathlib.Path,
    out: pathlib.Path,
    sums_path: pathlib.Path = sources.SHA256SUMS,
) -> Coverage:
    """Checks the station list, then writes an ARV of 1.0 for each station.

    Args:
        jma: The directory holding code_p.zip.
        out: The CSV file to write.
        sums_path: The SHA256SUMS file.

    Returns:
        How many stations there are and how many are in the table.

    Raises:
        sources.SourceError: The station list fails its check.
        ValueError: The station list cannot be read as expected.
        zipfile.BadZipFile: The station list is not a ZIP file.
        OSError: A file cannot be read or written.
    """
    station_list = jma / "code_p.zip"
    sources.verify(station_list, sources.read_sums(sums_path))
    stations = bulletin.read_stations(bulletin.read_zip(station_list))
    table = uniform_table(stations)
    write_table(out, table)
    return Coverage(stations=len(stations), with_arv=len(table))


def main(argv: Sequence[str] | None = None) -> int:
    """Runs the command line.

    Args:
        argv: The arguments after the program name. None reads sys.argv.

    Returns:
        The exit status: 0 on success, 1 when a source fails a check or
        cannot be read, or the table cannot be written.
    """
    parser = argparse.ArgumentParser(prog="python -m training.arv")
    parser.add_argument(
        "--sums", type=pathlib.Path, default=sources.SHA256SUMS
    )
    parser.add_argument(
        "--jma", type=pathlib.Path, default=sources.DEFAULT_JMA_DIRECTORY
    )
    parser.add_argument(
        "--ground", type=pathlib.Path, default=DEFAULT_GROUND_DIRECTORY
    )
    parser.add_argument("--out", type=pathlib.Path)
    parser.add_argument(
        "--uniform",
        action="store_true",
        help="write 1.0 for every station, without the ground data",
    )
    arguments = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        if arguments.uniform:
            coverage = build_uniform(
                arguments.jma, arguments.out or UNIFORM_TABLE, arguments.sums
            )
        else:
            coverage = build(
                arguments.jma,
                arguments.ground,
                arguments.out or DEFAULT_TABLE,
                arguments.sums,
            )
    except (
        sources.SourceError,
        ValueError,
        zipfile.BadZipFile,
        OSError,
    ) as error:
        _logger.error("%s", error)
        return 1
    print(coverage)
    return 0


@contextlib.contextmanager
def _open_csv(path: pathlib.Path) -> Iterator[IO[bytes]]:
    """Opens the one CSV file in a ZIP file.

    Returns:
        A context manager providing the CSV file, open for reading bytes.
    """
    with zipfile.ZipFile(path) as archive:
        names = [
            name
            for name in archive.namelist()
            if name.lower().endswith(".csv")
        ]
        if len(names) != 1:
            raise ValueError(f"{path}: {len(names)} CSV files instead of one")
        with archive.open(names[0]) as file:
            yield file


def _see(seen: set[str], code: str, path: pathlib.Path) -> None:
    if code in seen:
        raise ValueError(f"{path}: mesh {code} appears twice")
    seen.add(code)


def _finite(text: str) -> float | None:
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


if __name__ == "__main__":
    sys.exit(main())
