# Copyright 2026 oruponu
# SPDX-License-Identifier: MIT
"""Reads the JMA bulletin of seismic intensities and its station list.

Each i<year>.zip holds one i<year>.dat of 96-byte records: a quake starts with
hypocenter records, the first of which holds the adopted values, followed by
one record for each station that felt it. The kind in column 1 of the first
hypocenter record is A for a single quake and B for a group of quakes close
in time (a swarm) that share one set of station records. The hypocenter
records after the first, of any kind, are kept as members. code_p.zip holds
code_p.dat, a tab-separated list of every station with the period it was in
operation.
Columns are numbered from 1, as in the JMA format description.
"""

import codecs
import dataclasses
import datetime
import pathlib
import re
import zipfile

RECORD_LENGTH = 96
FELT_STRONGLY = frozenset("34ABCD7")
# The intensity classes of 5 lower or more.
STRONG_CLASSES = frozenset("ABCD7")
JMA_MAGNITUDE_TYPES = frozenset("JDdVv")

_CLASSES = frozenset("1234ABCD7")
_UNKNOWN_CLASS = "9"
_DIGITS = re.compile(rb"[0-9]+")
_DEGREES_MINUTES = re.compile(r"([0-9]+)([0-9]{2})")
_PERIOD = re.compile(r"[0-9]{12}")
_UNKNOWN_YEAR = "9999"
_UNKNOWN_FIELD = 99
_MAGNITUDE_SIGNS = {"-": 0, "A": 10, "B": 20, "C": 30}
_MAGNITUDE_COLUMNS = (53, 56)
_TIME_COLUMNS = ((2, 5), (6, 7), (8, 9), (10, 11), (12, 13), (14, 17))
_ADOPTED_KINDS = frozenset("AB")
# The day, hour, minute, and tenths of a second of the trigger time, and the
# minute and tenths of a second of the largest acceleration.
_TRIGGER_COLUMNS = ((9, 10), (11, 12), (13, 14), (15, 17))
_PEAK_COLUMNS = ((24, 25), (26, 28))
# A trigger on a day this many days or more before the origin's is taken to
# be in the next month.
_NEXT_MONTH_DAYS = 15
# A peak this much or more before its trigger is taken to be in the next hour.
_NEXT_HOUR = datetime.timedelta(minutes=30)


@dataclasses.dataclass(frozen=True)
class Period:
    """The time a station was in operation, in naive Japan Standard Time.

    Attributes:
        start: The first time the station was surely in operation.
        end: The time it stopped, or None while it is in operation.
    """

    start: datetime.datetime
    end: datetime.datetime | None

    def contains(self, time: datetime.datetime) -> bool:
        """Returns whether the station was in operation at time."""
        return self.start <= time and (self.end is None or time < self.end)


@dataclasses.dataclass(frozen=True)
class Station:
    """A station in code_p.dat.

    Attributes:
        number: The station number the records refer to.
        name: The name, as published.
        latitude_minutes: The latitude in whole minutes of arc.
        longitude_minutes: The longitude in whole minutes of arc.
        period: The time in operation, or None when it cannot be read.
    """

    number: str
    name: str
    latitude_minutes: int
    longitude_minutes: int
    period: Period | None

    @property
    def latitude(self) -> float:
        """The latitude in degrees."""
        return self.latitude_minutes / 60

    @property
    def longitude(self) -> float:
        """The longitude in degrees."""
        return self.longitude_minutes / 60


@dataclasses.dataclass(frozen=True)
class Record:
    """The shaking of one station in one quake.

    Attributes:
        station: The station number.
        intensity_class: The symbol of the intensity class (1 to 4, A to D
            for 5 lower to 6 upper, and 7), or None when it is not known.
        instrumental: The instrumental intensity, or None when it is missing.
        peak_time: The time of the largest acceleration in naive Japan
            Standard Time, or None when it cannot be read.
    """

    station: str
    intensity_class: str | None
    instrumental: float | None
    peak_time: datetime.datetime | None = None


@dataclasses.dataclass(frozen=True)
class Member:
    """A hypocenter record of a quake after the adopted one.

    Attributes:
        origin_time: The origin time in naive Japan Standard Time.
        latitude: The latitude of the epicenter in degrees.
        longitude: The longitude of the epicenter in degrees.
        depth: The depth in kilometers.
        magnitude: The JMA magnitude, read as for the adopted hypocenter.

    Each value is None when it cannot be read.
    """

    origin_time: datetime.datetime | None
    latitude: float | None
    longitude: float | None
    depth: float | None
    magnitude: float | None


@dataclasses.dataclass(frozen=True)
class Quake:
    """A quake with its adopted hypocenter and its records.

    Attributes:
        id: Columns 2 to 17 of the hypocenter record, the origin time as
            written.
        origin_time: The origin time in naive Japan Standard Time.
        latitude: The latitude of the epicenter in degrees.
        longitude: The longitude of the epicenter in degrees.
        depth: The depth in kilometers.
        magnitude: The JMA magnitude.
        records: The records of the stations that felt the quake.
        kind: The kind of the adopted hypocenter record, A or B.
        members: The hypocenter records after the adopted one, in the order
            of the file.
        maximum_class: The symbol of the largest intensity class, column 62.
        withheld: The stations whose records were left out by screening,
            which give no rows. read_quakes leaves it empty.
    """

    id: str
    origin_time: datetime.datetime
    latitude: float
    longitude: float
    depth: float
    magnitude: float
    records: tuple[Record, ...]
    kind: str = "A"
    members: tuple[Member, ...] = ()
    maximum_class: str | None = None
    withheld: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class LeftOut:
    """A quake of intensity 5 lower or more that was left out.

    Attributes:
        id: Columns 2 to 17 of the adopted hypocenter record.
        maximum_class: The symbol of the largest intensity class.
        reason: Why it was left out.
    """

    id: str
    maximum_class: str
    reason: str


@dataclasses.dataclass(frozen=True)
class QuakeCounts:
    """How many quakes were read, and why the others were left out.

    Attributes:
        read: Every quake in the file.
        other_kind: The adopted hypocenter is of neither kind A nor B.
        weak: The largest intensity is less than 3.
        no_jma_magnitude: Neither magnitude is of a JMA type, or the first
            one that is cannot be read.
        unreadable: The time, latitude, longitude, or depth cannot be read.
        left_out_strong: The quakes left out whose largest intensity is 5
            lower or more, in the order of the file, with the field above
            that counts each as the reason.
    """

    read: int
    other_kind: int
    weak: int
    no_jma_magnitude: int
    unreadable: int
    left_out_strong: tuple[LeftOut, ...] = ()


def read_stations(data: bytes) -> list[Station]:
    """Reads code_p.dat.

    A leading byte order mark and empty lines are skipped.

    Args:
        data: The file, UTF-8 text of lines with the number, the name, the
            latitude and the longitude in degrees and minutes (DDMM), the
            start (YYYYMMDDhhmm), and the end, which is empty for a station
            in operation.

    Returns:
        The stations in the order of the file.

    Raises:
        ValueError: A line is not UTF-8, has fewer than five columns, or has
            a coordinate that is not degrees and minutes. The message names
            the line.
    """
    lines = _lines(data.removeprefix(codecs.BOM_UTF8))
    stations = []
    for number, line in enumerate(lines, start=1):
        if not line:
            continue
        try:
            stations.append(_station(line.decode("utf-8")))
        except ValueError as error:
            raise ValueError(f"line {number}: {error}") from error
    return stations


def read_quakes(data: bytes) -> tuple[list[Quake], QuakeCounts]:
    """Reads i<year>.dat and keeps the quakes used for training.

    A quake is kept when its adopted hypocenter is of kind A or B, its
    largest intensity is 3 or more, it has a JMA magnitude (the first of the
    two magnitudes whose type is one), and its time, latitude, longitude, and
    depth can be read. The hypocenter records after the adopted one become
    its members.

    Args:
        data: The file, 96-byte records with CRLF or LF line endings.

    Returns:
        The kept quakes in the order of the file, and the counts.

    Raises:
        ValueError: A line is not 96 bytes, a station record comes before
            any hypocenter, a station record has a symbol that is not an
            intensity class, or two kept quakes have the same id. The
            message names the line.
    """
    lines = _lines(data)
    for index, line in enumerate(lines):
        if len(line) != RECORD_LENGTH:
            raise ValueError(
                f"line {index + 1}: {len(line)} bytes instead of"
                f" {RECORD_LENGTH}"
            )
    quakes: list[Quake] = []
    ids: set[str] = set()
    counts = dict.fromkeys(
        (
            field.name
            for field in dataclasses.fields(QuakeCounts)
            if field.name != "left_out_strong"
        ),
        0,
    )
    left_out: list[LeftOut] = []
    index = 0
    while index < len(lines):
        if not _is_hypocenter(lines[index]):
            raise ValueError(
                f"line {index + 1}: a station record before any hypocenter"
            )
        adopted = index
        while index < len(lines) and _is_hypocenter(lines[index]):
            index += 1
        first_record = index
        while index < len(lines) and not _is_hypocenter(lines[index]):
            index += 1
        members = tuple(
            _member(lines[number])
            for number in range(adopted + 1, first_record)
        )
        origin = _time(lines[adopted])
        records = tuple(
            _record(lines[number], number + 1, origin)
            for number in range(first_record, index)
        )
        counts["read"] += 1
        quake = _quake(lines[adopted], members, records)
        if isinstance(quake, str):
            counts[quake] += 1
            strong = _left_out(lines[adopted], quake)
            if strong is not None:
                left_out.append(strong)
            continue
        if quake.id in ids:
            raise ValueError(f"line {adopted + 1}: quake {quake.id} repeats")
        ids.add(quake.id)
        quakes.append(quake)
    return quakes, QuakeCounts(**counts, left_out_strong=tuple(left_out))


def read_zip(path: pathlib.Path) -> bytes:
    """Reads the one .dat file in a ZIP file.

    Args:
        path: The ZIP file.

    Returns:
        The contents of the .dat file.

    Raises:
        ValueError: The ZIP file does not hold exactly one .dat file.
        zipfile.BadZipFile: The file is not a ZIP file.
        OSError: The file cannot be read.
    """
    with zipfile.ZipFile(path) as archive:
        names = [
            name
            for name in archive.namelist()
            if name.lower().endswith(".dat")
        ]
        if len(names) != 1:
            raise ValueError(f"{path}: {len(names)} .dat files instead of one")
        return archive.read(names[0])


def _lines(data: bytes) -> list[bytes]:
    lines = data.split(b"\n")
    if lines[-1] == b"":
        lines.pop()
    return [line.removesuffix(b"\r") for line in lines]


def _station(line: str) -> Station:
    columns = line.split("\t")
    if len(columns) < 5:
        raise ValueError(f"{len(columns)} columns instead of at least 5")
    end = columns[5].strip() if len(columns) > 5 else ""
    return Station(
        number=columns[0].strip(),
        name=columns[1],
        latitude_minutes=_minutes(columns[2]),
        longitude_minutes=_minutes(columns[3]),
        period=_period(columns[4].strip(), end),
    )


def _minutes(text: str) -> int:
    match = _DEGREES_MINUTES.fullmatch(text.strip())
    if match is None or int(match[2]) >= 60:
        raise ValueError(f"{text!r} is not degrees and minutes")
    return int(match[1]) * 60 + int(match[2])


def _period(start: str, end: str) -> Period | None:
    begins = _period_time(start, is_start=True)
    if begins is None:
        return None
    if not end:
        return Period(begins, None)
    ends = _period_time(end, is_start=False)
    if ends is None or ends <= begins:
        return None
    return Period(begins, ends)


def _period_time(text: str, *, is_start: bool) -> datetime.datetime | None:
    """Reads a YYYYMMDDhhmm time in which 99 marks unknown fields.

    The fields from the first 99 on are unknown. A start is taken at the
    beginning of the next unit, when the station surely operated, and an
    end at the beginning of the unit.

    Args:
        text: The time as written.
        is_start: Whether the time starts a period.

    Returns:
        The time, or None when the text is not 12 digits, its year is 9999,
        or it is not a date.
    """
    if not _PERIOD.fullmatch(text) or text[:4] == _UNKNOWN_YEAR:
        return None
    fields = [int(text[at : at + 2]) for at in range(4, 12, 2)]
    known = (
        fields.index(_UNKNOWN_FIELD)
        if _UNKNOWN_FIELD in fields
        else len(fields)
    )
    month, day, hour, minute = [*fields[:known], *(1, 1, 0, 0)[known:]]
    try:
        time = datetime.datetime(int(text[:4]), month, day, hour, minute)
    except ValueError:
        return None
    if not is_start or known == len(fields):
        return time
    if known == 0:
        return time.replace(year=time.year + 1)
    if known == 1:
        return (time + datetime.timedelta(days=31)).replace(day=1)
    if known == 2:
        return time + datetime.timedelta(days=1)
    return time + datetime.timedelta(hours=1)


def _is_hypocenter(line: bytes) -> bool:
    return "A" <= _column(line, 1) <= "Z"


def _record(
    line: bytes, number: int, origin: datetime.datetime | None
) -> Record:
    """Reads a station record.

    Args:
        line: The station record.
        number: The line number from 1, for the error message.
        origin: The origin time of the adopted hypocenter, which gives the
            year and month of the peak time, or None.

    Returns:
        The record.

    Raises:
        ValueError: The symbol in column 19 is not an intensity class.
    """
    symbol = _column(line, 19)
    if symbol != _UNKNOWN_CLASS and symbol not in _CLASSES:
        raise ValueError(
            f"line {number}: {symbol!r} is not an intensity class"
        )
    tenths = _integer(_field(line, 21, 22))
    return Record(
        station=_field(line, 1, 7).decode("ascii").strip(),
        intensity_class=None if symbol == _UNKNOWN_CLASS else symbol,
        instrumental=None if tenths is None else tenths / 10,
        peak_time=_peak_time(line, origin),
    )


def _peak_time(
    line: bytes, origin: datetime.datetime | None
) -> datetime.datetime | None:
    """Returns the time of the largest acceleration of a station record.

    The record gives the day, hour, minute, and second of its trigger, and
    only the minute and second of its largest acceleration. The year and
    month come from the origin, the next month when the trigger's day is
    _NEXT_MONTH_DAYS or more before the origin's, and the hour from the
    trigger, the next hour when the peak would come _NEXT_HOUR or more
    before the trigger.

    Args:
        line: The station record.
        origin: The origin time of the adopted hypocenter, or None.

    Returns:
        The time, or None when the origin is None or a field cannot be read.
    """
    trigger = _integers(line, _TRIGGER_COLUMNS)
    peak = _integers(line, _PEAK_COLUMNS)
    if origin is None or trigger is None or peak is None:
        return None
    day, hour, minute, tenths = trigger
    peak_minute, peak_tenths = peak
    if max(minute, peak_minute) >= 60 or max(tenths, peak_tenths) >= 600:
        return None
    year, month = origin.year, origin.month
    if day <= origin.day - _NEXT_MONTH_DAYS:
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    try:
        start = datetime.datetime(year, month, day, hour)
    except ValueError:
        return None
    triggered = start + datetime.timedelta(
        minutes=minute, milliseconds=tenths * 100
    )
    time = start + datetime.timedelta(
        minutes=peak_minute, milliseconds=peak_tenths * 100
    )
    if time <= triggered - _NEXT_HOUR:
        time += datetime.timedelta(hours=1)
    return time


def _left_out(line: bytes, reason: str) -> LeftOut | None:
    """Returns the quake left out, or None when it is not strong."""
    maximum = _column(line, 62)
    if maximum not in STRONG_CLASSES:
        return None
    return LeftOut(
        _field(line, 2, 17).decode("ascii", "replace"), maximum, reason
    )


def _member(line: bytes) -> Member:
    return Member(
        origin_time=_time(line),
        latitude=_angle(_field(line, 22, 24), _field(line, 25, 28)),
        longitude=_angle(_field(line, 33, 36), _field(line, 37, 40)),
        depth=_depth(_field(line, 45, 49)),
        magnitude=_magnitude(line),
    )


def _quake(
    line: bytes, members: tuple[Member, ...], records: tuple[Record, ...]
) -> Quake | str:
    """Returns the quake, or the QuakeCounts field of why it is left out."""
    if _column(line, 1) not in _ADOPTED_KINDS:
        return "other_kind"
    if _column(line, 62) not in FELT_STRONGLY:
        return "weak"
    magnitude = _magnitude(line)
    if magnitude is None:
        return "no_jma_magnitude"
    time = _time(line)
    latitude = _angle(_field(line, 22, 24), _field(line, 25, 28))
    longitude = _angle(_field(line, 33, 36), _field(line, 37, 40))
    depth = _depth(_field(line, 45, 49))
    if time is None or latitude is None or longitude is None or depth is None:
        return "unreadable"
    return Quake(
        id=_field(line, 2, 17).decode("ascii"),
        origin_time=time,
        latitude=latitude,
        longitude=longitude,
        depth=depth,
        magnitude=magnitude,
        records=records,
        kind=_column(line, 1),
        members=members,
        maximum_class=_column(line, 62),
    )


def _magnitude(line: bytes) -> float | None:
    for first in _MAGNITUDE_COLUMNS:
        if _column(line, first + 2) in JMA_MAGNITUDE_TYPES:
            return _magnitude_value(_field(line, first, first + 1))
    return None


def _magnitude_value(field: bytes) -> float | None:
    """Reads a magnitude of two characters, with letters for -1 to -3."""
    tenth = _integer(field[1:])
    if tenth is None:
        return None
    lead = _column(field, 1)
    if lead in _MAGNITUDE_SIGNS:
        return -(_MAGNITUDE_SIGNS[lead] + tenth) / 10
    tenths = _integer(field)
    return None if tenths is None else tenths / 10


def _time(line: bytes) -> datetime.datetime | None:
    values = _integers(line, _TIME_COLUMNS)
    if values is None:
        return None
    year, month, day, hour, minute, centiseconds = values
    try:
        time = datetime.datetime(year, month, day, hour, minute)
    except ValueError:
        return None
    return time + datetime.timedelta(milliseconds=centiseconds * 10)


def _integers(
    line: bytes, columns: tuple[tuple[int, int], ...]
) -> tuple[int, ...] | None:
    values = []
    for first, last in columns:
        value = _integer(_field(line, first, last))
        if value is None:
            return None
        values.append(value)
    return tuple(values)


def _angle(degrees: bytes, minutes: bytes) -> float | None:
    whole = _integer(degrees)
    hundredths = _integer(minutes)
    if whole is None or hundredths is None:
        return None
    return whole + hundredths / 100 / 60


def _depth(field: bytes) -> float | None:
    """Reads a depth, F5.2 when free and I3 then two spaces when fixed."""
    if field[3:].strip():
        hundredths = _integer(field)
        return None if hundredths is None else hundredths / 100
    kilometers = _integer(field[:3])
    return None if kilometers is None else float(kilometers)


def _field(line: bytes, first: int, last: int) -> bytes:
    return line[first - 1 : last]


def _column(line: bytes, column: int) -> str:
    return chr(line[column - 1])


def _integer(field: bytes) -> int | None:
    digits = field.strip(b" ")
    return int(digits) if _DIGITS.fullmatch(digits) else None
