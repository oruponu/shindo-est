# Copyright 2026 oruponu
# SPDX-License-Identifier: MIT
"""Tests which quakes and records are attributed to the adopted hypocenter."""

import dataclasses
import datetime
import unittest
from unittest import mock

from training import attribution
from training import bulletin

_ORIGIN = datetime.datetime(2010, 6, 1, 12, 0)
_LATITUDE = 35.0
_LONGITUDE = 139.0
_DEPTH = 10.0


def _member(
    *, seconds=0.0, north=0.0, east=0.0, depth=_DEPTH, magnitude=None
):
    return bulletin.Member(
        origin_time=_ORIGIN + datetime.timedelta(seconds=seconds),
        latitude=_LATITUDE + north,
        longitude=_LONGITUDE + east,
        depth=depth,
        magnitude=magnitude,
    )


def _records():
    return (
        bulletin.Record("7654321", "4", 4.2),
        bulletin.Record("7654322", "3", 3.1),
    )


def _quake(*, kind="B", members=(), magnitude=6.0, maximum_class="4"):
    return bulletin.Quake(
        id="201006011200 000",
        origin_time=_ORIGIN,
        latitude=_LATITUDE,
        longitude=_LONGITUDE,
        depth=_DEPTH,
        magnitude=magnitude,
        records=_records(),
        kind=kind,
        members=members,
        maximum_class=maximum_class,
    )


def _stations():
    period = bulletin.Period(datetime.datetime(2000, 1, 1), None)
    return [
        bulletin.Station("7654321", "One", 35 * 60 + 6, 139 * 60, period),
        bulletin.Station("7654322", "Two", 35 * 60 - 6, 139 * 60, period),
    ]


def _reason(quake):
    """Returns the group reason the quake is left out for, or None."""
    kept, counts = attribution.screen([quake], _stations())
    if kept:
        return None
    (reason,) = (
        reason
        for reason, count in counts.quakes_left_out[quake.kind].items()
        if count
    )
    return reason


def _nonzero(counts):
    return {reason: count for reason, count in counts.items() if count}


class PredictionTest(unittest.TestCase):

    def test_predicted_intensity_follows_si_and_midorikawa(self):
        for args, expected in (
            ((7.3, 10.0, 50.0), 4.9135282339192),
            ((5.0, 10.0, 10.0), 3.6835250101262895),
            ((6.0, 30.0, 200.0), 1.8596642741641565),
            ((4.0, 10.0, 1.0), 3.460230610404257),
        ):
            with self.subTest(args=args):
                self.assertAlmostEqual(
                    attribution.predicted_intensity(*args),
                    expected,
                    places=12,
                )

    def test_distance_on_the_sphere(self):
        for args, expected in (
            ((35.0, 139.0, 36.0, 139.0), 111.19506627089889),
            ((35.0, 139.0, 35.0, 140.0), 91.08528549974062),
        ):
            with self.subTest(args=args):
                self.assertAlmostEqual(
                    attribution.distance(*args), expected, places=9
                )


class GroupTest(unittest.TestCase):

    def test_kind_a_passes_unchanged(self):
        quake = _quake(kind="A")

        kept, counts = attribution.screen([quake], _stations())

        self.assertEqual(len(kept), 1)
        self.assertIs(kept[0], quake)
        self.assertEqual(counts.kept, {"A": 1, "B": 0})

    def test_kind_a_with_members_is_not_judged_as_a_group(self):
        quake = _quake(
            kind="A", members=(_member(seconds=30, magnitude=5.9),)
        )

        kept, counts = attribution.screen([quake], _stations())

        self.assertEqual(kept, [quake])
        self.assertEqual(counts.kept, {"A": 1, "B": 0})

    def test_unreadable_member_leaves_the_group_out(self):
        member = _member(seconds=5, magnitude=4.0)
        quake = _quake(members=(dataclasses.replace(member, depth=None),))

        kept, counts = attribution.screen([quake], _stations())

        self.assertEqual(kept, [])
        self.assertEqual(counts.kept, {"A": 0, "B": 0})
        self.assertEqual(counts.quakes_left_out["B"]["unreadable_member"], 1)
        self.assertEqual(
            counts.records_left_out["B"]["unreadable_member"],
            len(quake.records),
        )

    def test_blank_member_near_a_known_member_is_merged(self):
        cases = {
            "noto": (
                _member(seconds=13, north=0.1, magnitude=5.9),
                _member(seconds=11.8, north=0.1, depth=11.5),
            ),
            "exactly 2 s and 5 km": (_member(seconds=2.0, depth=15.0),),
        }
        for name, members in cases.items():
            with self.subTest(name):
                quake = _quake(magnitude=7.6, members=members)
                self.assertIsNone(_reason(quake))

    def test_blank_member_elsewhere_leaves_the_group_out(self):
        cases = {
            "sanriku": (_member(seconds=-8, north=0.267),),
            "2.1 s from every known member": (
                _member(seconds=2.1),
                _member(seconds=20, north=0.2, magnitude=5.0),
            ),
            "5.1 km deeper": (_member(seconds=1, depth=15.1),),
        }
        for name, members in cases.items():
            with self.subTest(name):
                quake = _quake(magnitude=7.3, members=members)
                self.assertEqual(_reason(quake), "blank_magnitude")

    def test_close_magnitude_keeps_a_margin_of_exactly_1(self):
        for adopted, member, reason in (
            (6.5, 5.5, None),
            (6.5, 5.6, "close_magnitude"),
            (4.1, 3.1, None),
        ):
            with self.subTest(adopted=adopted, member=member):
                quake = _quake(
                    magnitude=adopted,
                    members=(_member(seconds=30, magnitude=member),),
                )
                self.assertEqual(_reason(quake), reason)

    def test_distant_member_leaves_the_group_out(self):
        for north, reason in ((0.89, None), (0.9, "distant_member")):
            with self.subTest(north=north):
                quake = _quake(
                    members=(_member(seconds=30, north=north, magnitude=4.0),)
                )
                self.assertEqual(_reason(quake), reason)

    def test_merged_blank_member_is_not_judged_as_distant(self):
        quake = _quake(
            members=(
                _member(seconds=13, north=0.89, magnitude=4.0),
                _member(seconds=12, north=0.92),
            )
        )

        self.assertIsNone(_reason(quake))

    def test_distant_member_at_exactly_100_km(self):
        quake = _quake(members=(_member(seconds=30, magnitude=4.0),))

        with mock.patch.object(attribution, "distance", return_value=100.0):
            self.assertEqual(_reason(quake), "distant_member")

    def test_lists_strong_groups_left_out(self):
        quake = _quake(
            maximum_class="B", members=(_member(seconds=30, magnitude=5.5),)
        )

        _, counts = attribution.screen([quake], _stations())

        self.assertEqual(
            counts.left_out_strong,
            (bulletin.LeftOut(quake.id, "B", "close_magnitude"),),
        )

    def test_keeps_the_order_and_counts_across_quakes(self):
        close = (_member(seconds=30, magnitude=5.5),)
        quakes = [
            dataclasses.replace(_quake(), id="201006011200 000"),
            dataclasses.replace(_quake(members=close), id="201006011300 000"),
            dataclasses.replace(_quake(kind="A"), id="201006011400 000"),
            dataclasses.replace(_quake(members=close), id="201006011500 000"),
        ]

        kept, counts = attribution.screen(iter(quakes), _stations())

        self.assertEqual(kept, [quakes[0], quakes[2]])
        self.assertEqual(counts.kept, {"A": 1, "B": 1})
        self.assertEqual(
            _nonzero(counts.quakes_left_out["B"]), {"close_magnitude": 2}
        )
        self.assertEqual(
            _nonzero(counts.records_left_out["B"]),
            {"close_magnitude": len(quakes[1].records) * 2},
        )

    def test_counts_a_group_under_the_first_rule_only(self):
        members = [
            _member(seconds=5, depth=None, magnitude=3.0),
            _member(seconds=30),
            _member(seconds=40, north=1.0, magnitude=5.5),
            _member(seconds=50, north=1.0, magnitude=4.0),
        ]
        for reason in (
            "unreadable_member",
            "blank_magnitude",
            "close_magnitude",
            "distant_member",
        ):
            with self.subTest(reason):
                quake = _quake(members=tuple(members))
                _, counts = attribution.screen([quake], _stations())
                self.assertEqual(
                    _nonzero(counts.quakes_left_out["B"]), {reason: 1}
                )
                self.assertEqual(
                    _nonzero(counts.records_left_out["B"]),
                    {reason: len(quake.records)},
                )
                members.pop(0)

    def test_counts_have_every_reason(self):
        kept, counts = attribution.screen([], _stations())

        self.assertEqual(kept, [])
        groups = (
            "unreadable_member",
            "blank_magnitude",
            "close_magnitude",
            "distant_member",
            "weak_after_screening",
        )
        reasons = groups + ("another_member", "early_peak", "same_station")
        self.assertEqual(
            counts,
            attribution.Counts(
                kept={"A": 0, "B": 0},
                quakes_left_out={
                    kind: dict.fromkeys(groups, 0) for kind in "AB"
                },
                records_left_out={
                    kind: dict.fromkeys(reasons, 0) for kind in "AB"
                },
                left_out_strong=(),
            ),
        )


if __name__ == "__main__":
    unittest.main()
