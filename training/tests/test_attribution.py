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


def _record(station, symbol="4", peak=None):
    peak_time = None if peak is None else _seconds(peak)
    return bulletin.Record(station, symbol, 4.0, peak_time)


def _seconds(seconds):
    return _ORIGIN + datetime.timedelta(seconds=seconds)


def _quake(
    *,
    kind="B",
    members=(),
    magnitude=6.0,
    maximum_class="4",
    depth=_DEPTH,
    records=None,
):
    return bulletin.Quake(
        id="201006011200 000",
        origin_time=_ORIGIN,
        latitude=_LATITUDE,
        longitude=_LONGITUDE,
        depth=depth,
        magnitude=magnitude,
        records=_records() if records is None else records,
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


def _station(number, latitude):
    period = bulletin.Period(datetime.datetime(2000, 1, 1), None)
    return bulletin.Station(
        number, number, round(latitude * 60), round(_LONGITUDE * 60), period
    )


# A station at the adopted epicenter, and one at (35.5, 139), 55.6 km north.
_HERE = "7654301"
_NORTH = "7654302"
_UNLISTED = "7654399"
# A peak time, in seconds from the origin, early enough to be an early_peak
# at any station.
_EARLY = -10.0
_RECORD_STATIONS = (_station(_HERE, 35.0), _station(_NORTH, 35.5))


def _predictions(member_intensity):
    """Returns a stand-in for attribution.predicted_intensity.

    The stand-in gives 3.0 for the adopted M6.0, and for other magnitudes
    member_intensity within 20 km of the hypocenter and 0.0 beyond.
    """

    def predicted(magnitude, depth, hypocentral):
        del depth  # Unused.
        if magnitude == 6.0:
            return 3.0
        return member_intensity if hypocentral < 20 else 0.0

    return predicted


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


class RecordTest(unittest.TestCase):

    def test_records_nearer_another_member_are_left_out(self):
        quake = _quake(
            members=(_member(seconds=30, north=0.5, magnitude=5.0),),
            records=(_record(_NORTH), _record(_HERE)),
        )

        kept, counts = attribution.screen([quake], _RECORD_STATIONS)

        self.assertEqual([r.station for r in kept[0].records], [_HERE])
        self.assertEqual(kept[0].withheld, (_NORTH,))
        self.assertEqual(
            _nonzero(counts.records_left_out["B"]), {"another_member": 1}
        )

    def test_contribution_margin_is_inclusive(self):
        for member_intensity, withheld in ((2.5, (_HERE,)), (2.4, ())):
            with self.subTest(member_intensity=member_intensity):
                quake = _quake(
                    members=(_member(seconds=30, magnitude=5.0),),
                    records=(_record(_HERE), _record(_NORTH)),
                )
                with mock.patch.object(
                    attribution,
                    "predicted_intensity",
                    side_effect=_predictions(member_intensity),
                ):
                    kept, _ = attribution.screen([quake], _RECORD_STATIONS)
                self.assertEqual(kept[0].withheld, withheld)

    def test_early_peak_is_left_out_in_both_kinds(self):
        cases = ((4.9, {"early_peak": 1}), (5.0, {}), (None, {}))
        for kind in "AB":
            for peak, left_out in cases:
                with self.subTest(kind=kind, peak=peak):
                    quake = _quake(
                        kind=kind,
                        depth=85.0,
                        records=(_record(_HERE, peak=peak), _record(_NORTH)),
                    )
                    kept, counts = attribution.screen(
                        [quake], _RECORD_STATIONS
                    )
                    self.assertEqual(len(kept), 1)
                    self.assertEqual(
                        _nonzero(counts.records_left_out[kind]), left_out
                    )

    def test_early_peak_uses_the_hypocentral_distance(self):
        # At 55.6 km north and a depth of 10 km, the limit is at +1.65 s.
        quake = _quake(
            kind="A", records=(_record(_NORTH, peak=1.0), _record(_HERE))
        )

        kept, counts = attribution.screen([quake], _RECORD_STATIONS)

        self.assertEqual([r.station for r in kept[0].records], [_HERE])
        self.assertEqual(kept[0].withheld, (_NORTH,))
        self.assertEqual(
            _nonzero(counts.records_left_out["A"]), {"early_peak": 1}
        )

    def test_another_member_counts_before_early_peak(self):
        quake = _quake(
            members=(_member(seconds=30, north=0.5, magnitude=5.0),),
            records=(_record(_NORTH, peak=_EARLY), _record(_HERE)),
        )

        _, counts = attribution.screen([quake], _RECORD_STATIONS)

        self.assertEqual(
            _nonzero(counts.records_left_out["B"]), {"another_member": 1}
        )

    def test_a_station_with_one_left_out_record_is_withheld(self):
        quake = _quake(
            kind="A",
            records=(
                _record(_HERE, peak=_EARLY),
                _record(_HERE),
                _record(_NORTH),
            ),
        )

        kept, counts = attribution.screen([quake], _RECORD_STATIONS)

        self.assertEqual([r.station for r in kept[0].records], [_NORTH])
        self.assertEqual(kept[0].withheld, (_HERE,))
        self.assertEqual(
            _nonzero(counts.records_left_out["A"]),
            {"early_peak": 1, "same_station": 1},
        )

    def test_weak_after_screening_leaves_the_group_out(self):
        quake = _quake(
            members=(_member(seconds=30, north=0.5, magnitude=5.0),),
            records=(_record(_NORTH, "4"), _record(_HERE, "2")),
        )

        kept, counts = attribution.screen([quake], _RECORD_STATIONS)

        self.assertEqual(kept, [])
        self.assertEqual(
            _nonzero(counts.quakes_left_out["B"]), {"weak_after_screening": 1}
        )
        self.assertEqual(
            _nonzero(counts.records_left_out["B"]), {"weak_after_screening": 2}
        )

    def test_unknown_station_records_are_not_judged(self):
        record = _record(_UNLISTED, peak=_EARLY)
        quake = _quake(kind="A", records=(record, _record(_HERE)))

        kept, counts = attribution.screen([quake], _RECORD_STATIONS)

        self.assertIs(kept[0], quake)
        self.assertEqual(_nonzero(counts.records_left_out["A"]), {})

        quake = _quake(records=(_record(_UNLISTED), _record(_HERE, "2")))

        kept, counts = attribution.screen([quake], _RECORD_STATIONS)

        self.assertEqual(kept, [])
        self.assertEqual(
            _nonzero(counts.quakes_left_out["B"]), {"weak_after_screening": 1}
        )

    def test_kind_a_is_checked_for_intensity_3_only_after_a_left_out_record(
        self,
    ):
        quake = _quake(
            kind="A", records=(_record(_HERE, "2"), _record(_NORTH, "2"))
        )

        kept, _ = attribution.screen([quake], _RECORD_STATIONS)

        self.assertEqual(kept, [quake])

        quake = _quake(
            kind="A",
            records=(_record(_HERE, "4", peak=_EARLY), _record(_NORTH, "2")),
        )

        kept, counts = attribution.screen([quake], _RECORD_STATIONS)

        self.assertEqual(kept, [])
        self.assertEqual(
            _nonzero(counts.quakes_left_out["A"]), {"weak_after_screening": 1}
        )

    def test_left_out_strong_lists_quakes_of_5_lower_or_more(self):
        quakes = [
            dataclasses.replace(
                _quake(
                    maximum_class=maximum,
                    records=(_record(_UNLISTED), _record(_HERE, "2")),
                ),
                id=quake_id,
            )
            for quake_id, maximum in (
                ("201006011200 000", "A"),
                ("201006011300 000", "4"),
            )
        ]

        _, counts = attribution.screen(quakes, _RECORD_STATIONS)

        self.assertEqual(
            counts.left_out_strong,
            (
                bulletin.LeftOut(
                    "201006011200 000", "A", "weak_after_screening"
                ),
            ),
        )


if __name__ == "__main__":
    unittest.main()
