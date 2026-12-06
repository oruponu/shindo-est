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

The predicted intensity is that of Si and Midorikawa (1999),
doi:10.3130/aijs.64.63_2, with the coefficients for crustal quakes and
without the amplification of the site, which cancels when two hypocenters
are compared at one station.
"""

from collections.abc import Iterable, Sequence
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
        stations: The stations of the bulletin.

    Returns:
        The quakes kept, in the order given, and the counts.
    """
    del stations  # Unused until the rules on records are added.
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
        reason = _group_reason(quake)
        if reason is None:
            counts.kept[quake.kind] += 1
            kept.append(quake)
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


def _group_reason(quake: bulletin.Quake) -> str | None:
    """Returns the GROUP_REASONS entry that leaves the quake out, or None."""
    if quake.kind != "B":
        return None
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
    return None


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
