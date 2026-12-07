# Copyright 2026 oruponu
# SPDX-License-Identifier: MIT
"""Decides which quakes and records belong to the adopted hypocenter.

A quake of kind B is a group of quakes close in time that share one set of
station records. Its records are taken to be those of the adopted hypocenter
only when the other hypocenters of the group, its members, cannot have shaken
the stations much. A group is left out when:

1. A member has a time, latitude, longitude, or depth that cannot be read
   (unreadable_member).
2. A member has no JMA magnitude and is not within SAME_RUPTURE_SECONDS and
   SAME_RUPTURE_KILOMETERS (between hypocenters) of a member with one or of
   the adopted hypocenter (blank_magnitude). A member that is within them is
   taken to be the start of the same rupture and is not counted further.
3. The adopted magnitude is not MAGNITUDE_MARGIN or more above the magnitude
   of every other member, compared in tenths (close_magnitude).
4. A member with a JMA magnitude is DISTANT_MEMBER_KILOMETERS or more from
   the adopted epicenter (distant_member).

The rules are applied in this order, and a group is counted under the first
one that leaves it out. Quakes of kind A are not groups and pass, even
when hypocenter records of other kinds follow the adopted one.

Then each record of a listed station is left out when:

5. In a group, the predicted intensity of a member with a JMA magnitude
   is CONTRIBUTION_MARGIN or less below that of the adopted hypocenter
   (another_member).
6. Its peak comes strictly earlier than P_TOLERANCE_SECONDS before the
   first P wave of the adopted hypocenter could arrive, at P_SPEED
   (early_peak). This rule only applies to records with a peak time.

A record is counted under the first of these that leaves it out. When one
record of a station is left out, the other records of that station are
left out too (same_station), and the station is withheld. A group, or a
quake of kind A that lost a record, is then left out when no record of a
listed station of intensity 3 or more remains (weak_after_screening). The
records of a quake left out count under the reason of the quake.

The predicted intensity is that of Si and Midorikawa (1999),
doi:10.3130/aijs.64.63_2, with the coefficients for crustal quakes and
without the amplification of the site, which cancels when two hypocenters
are compared at one station.
"""

from collections.abc import Iterable, Mapping, Sequence
import dataclasses
import datetime
import math

from training import bulletin

MAGNITUDE_MARGIN = 1.0
SAME_RUPTURE_SECONDS = 2.0
SAME_RUPTURE_KILOMETERS = 5.0
DISTANT_MEMBER_KILOMETERS = 100.0
CONTRIBUTION_MARGIN = 0.5
# The speed of the first P wave in km/s, and how much earlier than its
# arrival a peak may come.
P_SPEED = 8.5
P_TOLERANCE_SECONDS = 5.0
# The mean radius of the Earth in kilometers.
EARTH_RADIUS = 6371.008

GROUP_REASONS = (
    "unreadable_member",
    "blank_magnitude",
    "close_magnitude",
    "distant_member",
    "weak_after_screening",
)
RECORD_REASONS = ("another_member", "early_peak", "same_station")

_KINDS = ("A", "B")
# The difference of the JMA magnitude from the moment magnitude.
_MOMENT_OFFSET = 0.171


@dataclasses.dataclass(frozen=True)
class Counts:
    """How many quakes and records were kept or left out.

    Attributes:
        kept: The number of quakes kept, by kind.
        quakes_left_out: The number of quakes left out, by kind and by
            GROUP_REASONS.
        records_left_out: The number of records left out, by kind and by
            GROUP_REASONS and RECORD_REASONS. The records of a quake left
            out count under the reason of the quake.
        left_out_strong: The quakes left out whose largest intensity is 5
            lower or more, in the order they were given.
    """

    kept: dict[str, int]
    quakes_left_out: dict[str, dict[str, int]]
    records_left_out: dict[str, dict[str, int]]
    left_out_strong: tuple[bulletin.LeftOut, ...]


def predicted_intensity(
    magnitude: float, depth: float, hypocentral: float
) -> float:
    """Returns the instrumental intensity predicted on engineering bedrock.

    Args:
        magnitude: The JMA magnitude.
        depth: The depth of the hypocenter in kilometers.
        hypocentral: The distance from the hypocenter in kilometers.

    Returns:
        The instrumental intensity, without the amplification of the site.
    """
    moment = magnitude - _MOMENT_OFFSET
    fault = max(hypocentral - 0.5 * 10 ** (0.5 * moment - 1.85), 3.0)
    log_velocity = (
        0.58 * moment
        + 0.0038 * depth
        - 1.29
        - math.log10(fault + 0.0028 * 10 ** (0.5 * moment))
        - 0.002 * fault
    )
    return 2.68 + 1.72 * log_velocity


def distance(
    latitude1: float, longitude1: float, latitude2: float, longitude2: float
) -> float:
    """Returns the great-circle distance between two points in kilometers."""
    phi1 = math.radians(latitude1)
    phi2 = math.radians(latitude2)
    half_latitude = (phi2 - phi1) / 2
    half_longitude = math.radians(longitude2 - longitude1) / 2
    sine = math.sqrt(
        math.sin(half_latitude) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(half_longitude) ** 2
    )
    return 2 * EARTH_RADIUS * math.asin(min(sine, 1.0))


def screen(
    quakes: Iterable[bulletin.Quake], stations: Sequence[bulletin.Station]
) -> tuple[list[bulletin.Quake], Counts]:
    """Keeps the quakes whose records belong to the adopted hypocenter.

    Args:
        quakes: The quakes read from the bulletin, of kind A or B.
        stations: The stations of the bulletin. Records of other stations
            are not judged.

    Returns:
        A tuple (kept, counts), where kept is the quakes kept, in the order
        given, and counts is the Counts. A quake kept has the records left
        out removed and their stations in withheld.
    """
    listed = {station.number: station for station in stations}
    kept: list[bulletin.Quake] = []
    counts = Counts(
        kept=dict.fromkeys(_KINDS, 0),
        quakes_left_out={
            kind: dict.fromkeys(GROUP_REASONS, 0) for kind in _KINDS
        },
        records_left_out={
            kind: dict.fromkeys(GROUP_REASONS + RECORD_REASONS, 0)
            for kind in _KINDS
        },
        left_out_strong=(),
    )
    left_out: list[bulletin.LeftOut] = []
    for quake in quakes:
        reason, screened, reasons = _judge(quake, listed)
        if reason is None:
            counts.kept[quake.kind] += 1
            for record_reason in reasons:
                counts.records_left_out[quake.kind][record_reason] += 1
            kept.append(screened)
            continue
        counts.quakes_left_out[quake.kind][reason] += 1
        counts.records_left_out[quake.kind][reason] += len(quake.records)
        if quake.maximum_class in bulletin.STRONG_CLASSES:
            left_out.append(
                bulletin.LeftOut(quake.id, quake.maximum_class, reason)
            )
    return kept, dataclasses.replace(counts, left_out_strong=tuple(left_out))


@dataclasses.dataclass(frozen=True)
class _Hypocenter:
    """A hypocenter whose time, position, and depth can all be read.

    Attributes:
        origin_time: The origin time in naive Japan Standard Time.
        latitude: The latitude of the epicenter in degrees.
        longitude: The longitude of the epicenter in degrees.
        depth: The depth in kilometers.
        magnitude: The JMA magnitude, or None when it is blank.
    """

    origin_time: datetime.datetime
    latitude: float
    longitude: float
    depth: float
    magnitude: float | None


def _judge(
    quake: bulletin.Quake, listed: Mapping[str, bulletin.Station]
) -> tuple[str | None, bulletin.Quake, list[str]]:
    """Applies the rules to a quake.

    Args:
        quake: The quake.
        listed: The stations by number.

    Returns:
        A tuple (reason, screened, reasons), where reason is the
        GROUP_REASONS entry that leaves the quake out, or None when it is
        kept; screened is the quake with the records left out removed, or
        the quake given when it is left out before its records are
        screened; and reasons is the list of the RECORD_REASONS entries of
        the records left out, empty in that case.
    """
    others = _other_members(quake)
    if isinstance(others, str):
        return others, quake, []
    screened, reasons = _screen_records(quake, others, listed)
    if (quake.kind == "B" or reasons) and not any(
        record.station in listed
        and record.intensity_class in bulletin.FELT_STRONGLY
        for record in screened.records
    ):
        return "weak_after_screening", screened, reasons
    return None, screened, reasons


def _other_members(quake: bulletin.Quake) -> str | list[_Hypocenter]:
    """Applies the rules on groups to a quake.

    Args:
        quake: The quake.

    Returns:
        The GROUP_REASONS entry that leaves the quake out, or else the
        members whose shaking is predicted at each station: those with a
        JMA magnitude.
    """
    if quake.kind != "B":
        return []
    members = [_hypocenter(member) for member in quake.members]
    readable = [member for member in members if member is not None]
    if len(readable) < len(members):
        return "unreadable_member"
    adopted = _Hypocenter(
        quake.origin_time,
        quake.latitude,
        quake.longitude,
        quake.depth,
        quake.magnitude,
    )
    others = [member for member in readable if member.magnitude is not None]
    blank = [member for member in readable if member.magnitude is None]
    known = [adopted, *others]
    if not all(any(_same_rupture(b, k) for k in known) for b in blank):
        return "blank_magnitude"
    margin = round(MAGNITUDE_MARGIN * 10)
    if any(
        round((quake.magnitude - member.magnitude) * 10) < margin
        for member in others
        if member.magnitude is not None
    ):
        return "close_magnitude"
    if any(
        distance(
            quake.latitude, quake.longitude, member.latitude, member.longitude
        )
        >= DISTANT_MEMBER_KILOMETERS
        for member in others
    ):
        return "distant_member"
    return others


def _screen_records(
    quake: bulletin.Quake,
    others: Sequence[_Hypocenter],
    listed: Mapping[str, bulletin.Station],
) -> tuple[bulletin.Quake, list[str]]:
    """Applies the rules on records to a quake.

    Args:
        quake: The quake, which passed the rules on groups.
        others: The members whose shaking is predicted.
        listed: The stations by number.

    Returns:
        A tuple (screened, reasons), where screened is the quake without
        the records left out, or the quake given when no record is left
        out, and reasons is the list of the RECORD_REASONS entries of the
        records left out.
    """
    reasons: dict[int, str] = {}
    for index, record in enumerate(quake.records):
        station = listed.get(record.station)
        if station is None:
            continue
        reason = _record_reason(quake, record, station, others)
        if reason is not None:
            reasons[index] = reason
    if not reasons:
        return quake, []
    withheld = sorted({quake.records[index].station for index in reasons})
    records = []
    for index, record in enumerate(quake.records):
        if record.station not in withheld:
            records.append(record)
        elif index not in reasons:
            reasons[index] = "same_station"
    screened = dataclasses.replace(
        quake, records=tuple(records), withheld=tuple(withheld)
    )
    return screened, list(reasons.values())


def _record_reason(
    quake: bulletin.Quake,
    record: bulletin.Record,
    station: bulletin.Station,
    others: Sequence[_Hypocenter],
) -> str | None:
    """Returns the RECORD_REASONS entry that leaves a record out, or None.

    Args:
        quake: The quake, which passed the rules on groups.
        record: A record of the quake at a listed station.
        station: The station of the record.
        others: The members whose shaking is predicted, empty for a quake
            of kind A.
    """
    hypocentral = _hypocentral(
        quake.latitude, quake.longitude, quake.depth, station
    )
    if others:
        floor = (
            predicted_intensity(quake.magnitude, quake.depth, hypocentral)
            - CONTRIBUTION_MARGIN
        )
        for member in others:
            if member.magnitude is None:
                continue
            distance_from_member = _hypocentral(
                member.latitude, member.longitude, member.depth, station
            )
            predicted = predicted_intensity(
                member.magnitude, member.depth, distance_from_member
            )
            if predicted >= floor:
                return "another_member"
    if record.peak_time is not None:
        limit = quake.origin_time + datetime.timedelta(
            seconds=hypocentral / P_SPEED - P_TOLERANCE_SECONDS
        )
        if record.peak_time < limit:
            return "early_peak"
    return None


def _hypocentral(
    latitude: float, longitude: float, depth: float, station: bulletin.Station
) -> float:
    """Returns the distance from a hypocenter to a station in kilometers."""
    return math.hypot(
        distance(latitude, longitude, station.latitude, station.longitude),
        depth,
    )


def _hypocenter(member: bulletin.Member) -> _Hypocenter | None:
    if (
        member.origin_time is None
        or member.latitude is None
        or member.longitude is None
        or member.depth is None
    ):
        return None
    return _Hypocenter(
        member.origin_time,
        member.latitude,
        member.longitude,
        member.depth,
        member.magnitude,
    )


def _same_rupture(first: _Hypocenter, second: _Hypocenter) -> bool:
    """Tells whether two hypocenters are close enough to be one rupture."""
    seconds = abs((first.origin_time - second.origin_time).total_seconds())
    kilometers = math.hypot(
        distance(
            first.latitude, first.longitude, second.latitude, second.longitude
        ),
        first.depth - second.depth,
    )
    return (
        seconds <= SAME_RUPTURE_SECONDS
        and kilometers <= SAME_RUPTURE_KILOMETERS
    )
