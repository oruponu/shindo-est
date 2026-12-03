# Copyright 2026 oruponu
# SPDX-License-Identifier: MIT
"""Writes the hypocenter and the observed intensities of one quake.

The quake is read from the JMA Seismic Intensity Database, which gives the
hypocenter and the intensity class of each station that felt it, but not the
instrumental intensity. The stations are numbered as in code_p.dat, so the
quake file lists the stations of code_p.dat in operation at the origin time
and the observed class of those among them that felt the quake. The response
for a quake is saved and used again instead of asking the database twice.

Usage:
    python -m training.replay (--time YYYY-MM-DDThh:mm | --id ID)
        [--jma DIR] [--out DIR]
"""

import argparse
from collections.abc import Callable, Mapping, Sequence
import dataclasses
import datetime
import http.client
import json
import logging
import math
import pathlib
import re
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile

from training import bulletin
from training import features
from training import sources

API_URL = "https://www.data.jma.go.jp/eqdb/data/shindo/api/"
QUAKE_FORMAT = "shindo-est-quake-1"
DEFAULT_OUT = features.REPOSITORY / "training" / "data" / "replay"
SOURCE = (
    "Japan Meteorological Agency, Seismic Intensity Database"
    " (https://www.data.jma.go.jp/eqdb/data/shindo/)"
)

# Returns the body of the response to a form posted to a URL.
type Post = Callable[[str, Sequence[tuple[str, str]]], bytes]

_logger = logging.getLogger(__name__)

# The intensity class of each symbol, as in the JMA bulletin: 1 to 4, A to D
# for 5 lower to 6 upper, and 7.
_CLASSES = {
    "1": 1,
    "2": 2,
    "3": 3,
    "4": 4,
    "A": 5,
    "B": 6,
    "C": 7,
    "D": 8,
    "7": 9,
}
_ID = re.compile(r"[0-9]{14}")
_STATION_NUMBER = re.compile(r"[0-9]{7}")
_DEPTH = re.compile(r"([0-9]+) km")
_ORIGIN_TIME_FORMAT = "%Y/%m/%d %H:%M:%S.%f"
_TIMEOUT_SECONDS = 60
_USER_AGENT = "shindo-est"


class ReplayError(Exception):
    """A quake cannot be replayed from the database or the local files."""


@dataclasses.dataclass(frozen=True)
class Candidate:
    """A quake that the database found.

    Attributes:
        id: The database ID of the quake.
        origin_time: The origin time in Japan Standard Time, as written.
        name: The name of the epicenter region.
        magnitude: The JMA magnitude, as written.
    """

    id: str
    origin_time: str
    name: str
    magnitude: str


@dataclasses.dataclass(frozen=True)
class Event:
    """A quake with its hypocenter and the classes observed at stations.

    Attributes:
        id: The database ID of the quake.
        origin_time: The origin time in naive Japan Standard Time.
        name: The name of the epicenter region.
        latitude: The latitude of the epicenter in degrees.
        longitude: The longitude of the epicenter in degrees.
        depth: The depth in kilometers.
        magnitude: The JMA magnitude.
        observations: The station number and the intensity class, 1 to 9, of
            each station with a known class, in the order of the response.
        unknown_classes: The number of stations whose class symbol is not
            known.
    """

    id: str
    origin_time: datetime.datetime
    name: str
    latitude: float
    longitude: float
    depth: float
    magnitude: float
    observations: tuple[tuple[str, int], ...]
    unknown_classes: int


def search_form(minute: datetime.datetime) -> list[tuple[str, str]]:
    """Returns the form that searches for the quakes of one minute.

    Args:
        minute: The minute in Japan Standard Time.

    Returns:
        The names and values of the form, with every other condition left
        open.
    """
    date = f"{minute:%Y-%m-%d}"
    time = f"{minute:%H:%M}"
    return [
        ("mode", "search"),
        ("dateTimeF[]", date),
        ("dateTimeF[]", time),
        ("dateTimeT[]", date),
        ("dateTimeT[]", time),
        ("mag[]", "0.0"),
        ("mag[]", "9.9"),
        ("dep[]", "0"),
        ("dep[]", "999"),
        ("epi[]", "99"),
        ("pref[]", "99"),
        ("city[]", "99"),
        ("station[]", "99"),
        ("obsInt", "1"),
        ("maxInt", "1"),
        ("additionalC", "false"),
        ("Sort", "S0"),
        ("Comp", "C0"),
        ("seisCount", "false"),
        ("observed", "false"),
    ]


def find(minute: datetime.datetime, post: Post) -> list[Candidate]:
    """Finds the quakes of one minute in the database.

    Args:
        minute: The minute in Japan Standard Time.
        post: Sends the form to the database.

    Returns:
        The quakes in the order of the response.

    Raises:
        ReplayError: The database answers with a message or an unexpected
            response.
    """
    result = _result(post(API_URL, search_form(minute)))
    if not isinstance(result, list):
        raise ReplayError(f"unexpected search response: {result!r}")
    try:
        candidates = [
            Candidate(
                id=quake["id"],
                origin_time=quake["ot"],
                name=quake["name"],
                magnitude=quake["mag"],
            )
            for quake in result
        ]
    except (KeyError, TypeError) as error:
        raise ReplayError(f"unexpected search response: {error}") from error
    for candidate in candidates:
        for value in dataclasses.astuple(candidate):
            if not isinstance(value, str):
                raise ReplayError(f"unexpected search response: {value!r}")
    return candidates


def read_event(body: bytes) -> Event:
    """Reads the response for one quake.

    Args:
        body: The response of the database to the event form.

    Returns:
        The quake.

    Raises:
        ReplayError: The response is a message, lacks a field, has a value
            that cannot be read, or names a station twice. The message names
            the quake when it is known.
    """
    result = _result(body)
    if not isinstance(result, dict):
        raise ReplayError(f"unexpected event response: {result!r}")
    try:
        hypocenter = result["hyp"][0]
        records = result["int"]
        quake_id = hypocenter["id"]
    except (KeyError, IndexError, TypeError) as error:
        raise ReplayError(f"unexpected event response: {error}") from error
    if not isinstance(records, list):
        raise ReplayError(
            f"quake {quake_id}: the records are {records!r}, not a list"
        )
    try:
        return _event(quake_id, hypocenter, records)
    except (KeyError, TypeError, ValueError) as error:
        raise ReplayError(f"quake {quake_id}: {error}") from error


def quake_file(
    event: Event,
    stations: Sequence[bulletin.Station],
    retrieved: datetime.date,
) -> dict[str, object]:
    """Returns the quake file of a quake.

    Args:
        event: The quake.
        stations: Every station in code_p.dat.
        retrieved: The date the response was retrieved.

    Returns:
        The quake file as JSON values: the hypocenter, the source, the
        stations in operation at the origin time, the observed class of
        those among them that felt the quake, and the number of observations
        left out because the station was not in operation or the class was
        not known. A station listed more than once is listed once.

    Raises:
        ReplayError: The number of a station in operation is not 7 digits.
    """
    operating = sorted({
        station.number
        for station in stations
        if station.period is not None
        and station.period.contains(event.origin_time)
    })
    for number in operating:
        if _STATION_NUMBER.fullmatch(number) is None:
            raise ReplayError(
                f"station number {number!r} in code_p.dat is not 7 digits"
            )
    in_operation = set(operating)
    observations = sorted(
        (number, intensity_class)
        for number, intensity_class in event.observations
        if number in in_operation
    )
    return {
        "format": QUAKE_FORMAT,
        "id": event.id,
        "origin_time": _origin_time_text(event.origin_time),
        "epicenter_name": event.name,
        "hypocenter": {
            "latitude": event.latitude,
            "longitude": event.longitude,
            "depth": event.depth,
            "magnitude": event.magnitude,
        },
        "source": f"{SOURCE}, retrieved {retrieved.isoformat()}",
        "operating": operating,
        "observations": [
            {"station": number, "class": intensity_class}
            for number, intensity_class in observations
        ],
        "unmatched_stations": len(event.observations) - len(observations),
        "unknown_classes": event.unknown_classes,
    }


def fetch(
    *,
    minute: datetime.datetime | None,
    event_id: str | None,
    jma: pathlib.Path,
    out: pathlib.Path,
    post: Post | None = None,
    today: datetime.date | None = None,
) -> pathlib.Path:
    """Writes the quake file of one quake.

    Args:
        minute: The minute of the quake in Japan Standard Time, which must
            hold exactly one quake, or None when event_id is given.
        event_id: The database ID of the quake, or None to search by minute.
        jma: The directory holding code_p.zip.
        out: The directory of the quake files. The response for the quake is
            saved in its raw subdirectory with the date it was retrieved.
        post: Sends a form to the database. None uses urllib.
        today: The date written for a new response. None uses the date of
            the system.

    Returns:
        The path of the quake file, out/<id>.json.

    Raises:
        ReplayError: The database cannot be reached, the minute holds no
            quake or several quakes, the ID is not 14 digits, the database
            answers unexpectedly or for another quake, the saved response
            cannot be read, code_p.zip is not a ZIP file, or a station number
            in it is not 7 digits.
        ValueError: code_p.zip cannot be read as a station list.
        OSError: A file cannot be read or written.
    """
    send = _post if post is None else post
    quake_id = event_id if event_id is not None else _only_quake(minute, send)
    if _ID.fullmatch(quake_id) is None:
        raise ReplayError(f"{quake_id!r} is not a 14-digit quake ID")
    saved = out / "raw" / f"{quake_id}.json"
    if not saved.exists():
        body = send(API_URL, [("mode", "event"), ("id", quake_id)])
        received = read_event(body)
        if received.id != quake_id:
            raise ReplayError(
                f"the database answered quake {received.id} for {quake_id}"
            )
        retrieved_on = today if today is not None else datetime.date.today()
        saved.parent.mkdir(parents=True, exist_ok=True)
        _write_replacing(
            saved,
            json.dumps({
                "retrieved": retrieved_on.isoformat(),
                "response": json.loads(body),
            }),
        )
    event, retrieved = _saved_event(saved, quake_id)
    station_list = jma / "code_p.zip"
    try:
        stations = bulletin.read_stations(bulletin.read_zip(station_list))
    except zipfile.BadZipFile as error:
        raise ReplayError(f"{station_list}: {error}") from error
    quake = quake_file(event, stations, retrieved)
    path = out / f"{quake_id}.json"
    _write_replacing(path, json.dumps(quake, indent=1, allow_nan=False) + "\n")
    return path


def main(argv: Sequence[str] | None = None) -> int:
    """Runs the command line.

    Args:
        argv: The arguments after the program name. None reads sys.argv.

    Returns:
        The exit status: 0 on success, 1 when fetch raises one of the errors
        listed in its Raises section.
    """
    arguments = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        path = fetch(
            minute=arguments.time,
            event_id=arguments.id,
            jma=arguments.jma,
            out=arguments.out,
        )
    except (ReplayError, ValueError, OSError) as error:
        _logger.error("%s", error)
        return 1
    print(path)
    return 0


def _parser() -> argparse.ArgumentParser:
    """Returns the parser of the command line."""
    parser = argparse.ArgumentParser(prog="python -m training.replay")
    quake = parser.add_mutually_exclusive_group(required=True)
    quake.add_argument(
        "--time",
        type=_minute,
        help="the minute of the quake in Japan Standard Time, YYYY-MM-DDThh:mm",
    )
    quake.add_argument("--id", help="the database ID of the quake")
    parser.add_argument(
        "--jma", type=pathlib.Path, default=sources.DEFAULT_JMA_DIRECTORY
    )
    parser.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    return parser


def _minute(text: str) -> datetime.datetime:
    """Reads a minute written as YYYY-MM-DDThh:mm."""
    return datetime.datetime.strptime(text, "%Y-%m-%dT%H:%M")


def _only_quake(minute: datetime.datetime | None, post: Post) -> str:
    """Returns the ID of the only quake of a minute.

    Args:
        minute: The minute in Japan Standard Time, or None.
        post: Sends the form to the database.

    Returns:
        The database ID of the quake.

    Raises:
        ReplayError: The minute is None, holds no quake, or holds several
            quakes, which the message lists, or find raises it.
    """
    if minute is None:
        raise ReplayError("give the minute or the ID of the quake")
    candidates = find(minute, post)
    if not candidates:
        raise ReplayError(f"no quake at {minute:%Y-%m-%d %H:%M} JST")
    if len(candidates) > 1:
        listed = "; ".join(
            f"{candidate.id} at {candidate.origin_time} M{candidate.magnitude}"
            for candidate in candidates
        )
        raise ReplayError(
            f"{len(candidates)} quakes at {minute:%Y-%m-%d %H:%M} JST,"
            f" choose one with --id: {listed}"
        )
    return candidates[0].id


def _saved_event(
    saved: pathlib.Path, quake_id: str
) -> tuple[Event, datetime.date]:
    """Reads a saved response and the date it was retrieved.

    Args:
        saved: The saved response.
        quake_id: The ID of the quake the response must be for.

    Returns:
        The quake and the date its response was retrieved.

    Raises:
        ReplayError: The file is not a saved response for the quake. The
            message tells how to retrieve the quake again.
        OSError: The file cannot be read.
    """
    try:
        record = json.loads(saved.read_text(encoding="ascii"))
        event = read_event(json.dumps(record["response"]).encode("ascii"))
        retrieved = datetime.date.fromisoformat(record["retrieved"])
        if event.id != quake_id:
            raise ReplayError(f"holds quake {event.id}, not {quake_id}")
    except (ValueError, KeyError, TypeError, ReplayError) as error:
        raise ReplayError(
            f"{saved}: not a saved response for quake {quake_id} ({error});"
            " delete it to retrieve the quake again"
        ) from error
    return event, retrieved


def _write_replacing(path: pathlib.Path, text: str) -> None:
    """Writes a file in full before it replaces the previous one.

    The text goes to a new file of its own in the same directory, so that a
    run never sees a file that another run is writing.

    Args:
        path: The file to write.
        text: The ASCII text of the file.

    Raises:
        OSError: The file cannot be written.
    """
    written = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="ascii",
            dir=path.parent,
            prefix=f"{path.name}.",
            suffix=".partial",
            delete=False,
        ) as partial:
            written = pathlib.Path(partial.name)
            partial.write(text)
        written.replace(path)
    except BaseException:
        # Writing, closing (which flushes), or replacing failed.
        if written is not None:
            written.unlink(missing_ok=True)
        raise


def _result(body: bytes) -> object:
    """Returns the result of a response, raising on a message."""
    try:
        response = json.loads(body)
        result = response["res"]
    except (ValueError, KeyError, TypeError) as error:
        raise ReplayError(f"unexpected response: {error}") from error
    if isinstance(result, str):
        raise ReplayError(f"the database answered: {result}")
    return result


def _event(
    quake_id: str,
    hypocenter: Mapping[str, str],
    records: Sequence[Mapping[str, str]],
) -> Event:
    """Reads the hypocenter and the records of one quake.

    Args:
        quake_id: The database ID of the quake.
        hypocenter: The first hypocenter of the response.
        records: The intensity record of each station in the response.

    Returns:
        The quake.

    Raises:
        KeyError: A field is missing.
        ValueError: The depth is not in km, the epicenter name is not text,
            a value cannot be read or is not finite, or a station appears
            twice.
    """
    depth_text = hypocenter["dep"]
    depth = _DEPTH.fullmatch(depth_text)
    if depth is None:
        raise ValueError(f"the depth {depth_text!r} is not in km")
    name = hypocenter["name"]
    if not isinstance(name, str):
        raise ValueError(f"the epicenter name {name!r} is not text")
    observations = []
    seen = set()
    unknown_classes = 0
    for record in records:
        number = record["code"]
        if number in seen:
            raise ValueError(f"station {number} appears twice")
        seen.add(number)
        intensity_class = _CLASSES.get(record["char"])
        if intensity_class is None:
            unknown_classes += 1
            continue
        observations.append((number, intensity_class))
    values = {
        "latitude": float(hypocenter["lat"]),
        "longitude": float(hypocenter["lon"]),
        "depth": float(depth[1]),
        "magnitude": float(hypocenter["mag"]),
    }
    for field, value in values.items():
        if not math.isfinite(value):
            raise ValueError(f"the {field} {value} is not finite")
    return Event(
        id=quake_id,
        origin_time=datetime.datetime.strptime(
            hypocenter["ot"], _ORIGIN_TIME_FORMAT
        ),
        name=name,
        latitude=values["latitude"],
        longitude=values["longitude"],
        depth=values["depth"],
        magnitude=values["magnitude"],
        observations=tuple(observations),
        unknown_classes=unknown_classes,
    )


def _origin_time_text(time: datetime.datetime) -> str:
    """Writes an origin time with tenths of a second, as the database does."""
    return f"{time:%Y-%m-%dT%H:%M:%S}.{time.microsecond // 100_000}+09:00"


def _post(url: str, form: Sequence[tuple[str, str]]) -> bytes:
    """Posts a form with urllib and returns the body of the response.

    Args:
        url: The URL to post to.
        form: The names and values of the form.

    Returns:
        The body of the response.

    Raises:
        ReplayError: The request fails or the server answers with an HTTP
            error.
        OSError: The connection fails while the body is read.
    """
    request = urllib.request.Request(
        url,
        data=urllib.parse.urlencode(form).encode("ascii"),
        headers={"User-Agent": _USER_AGENT},
    )
    try:
        with urllib.request.urlopen(
            request, timeout=_TIMEOUT_SECONDS
        ) as response:
            body: bytes = response.read()
    except (urllib.error.URLError, http.client.HTTPException) as error:
        raise ReplayError(f"{url}: {error}") from error
    return body


if __name__ == "__main__":
    sys.exit(main())
