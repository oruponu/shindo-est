# Copyright 2026 oruponu
# SPDX-License-Identifier: MIT
"""Tests that quakes are read from the intensity database into quake files."""

import contextlib
import datetime
import io
import json
import pathlib
import tempfile
import unittest
import zipfile

from training import bulletin
from training import replay

_ID = "20260101120000"
_OTHER_ID = "20260101120030"
_MINUTE = datetime.datetime(2026, 1, 1, 12, 0)
_TODAY = datetime.date(2026, 12, 3)
# A depth written in words, which the database uses for very shallow quakes.
_SHALLOW = chr(0x3054) + chr(0x304F) + chr(0x6D45) + chr(0x3044)
_STATIONS = (
    "7654322\tSecond\t3540\t13945\t199604011200\t\n"
    "7654321\tFirst\t3520\t13900\t199604011200\t\n"
    "7654323\tClosed\t3530\t13930\t199604011200\t202001011200\n"
    "7654324\tLater\t3530\t13930\t202606011200\t\n"
    "7654325\tUnknown\t3530\t13930\t999999999999\t\n"
)


def _hypocenter(quake_id=_ID, depth="19 km", magnitude="7.7"):
    return {
        "id": quake_id,
        "ot": "2026/01/01 12:00:58.3",
        "name": "Test sea",
        "lat": "39.8417",
        "lon": "143.1570",
        "dep": depth,
        "mag": magnitude,
    }


def _record(code, symbol):
    return {"name": "Test", "code": code, "char": symbol}


def _event(records, **hypocenter):
    response = {"res": {"hyp": [_hypocenter(**hypocenter)], "int": records}}
    return json.dumps(response).encode("utf-8")


def _search(*quake_ids):
    response = {"res": [_hypocenter(quake_id) for quake_id in quake_ids]}
    return json.dumps(response).encode("utf-8")


def _station(number, start, end=None):
    return bulletin.Station(
        number=number,
        name="Test",
        latitude_minutes=2100,
        longitude_minutes=8340,
        period=bulletin.Period(start, end),
    )


def _failing_post(url, form):
    raise AssertionError(f"unexpected request to {url} with {form}")


class ReplayTest(unittest.TestCase):

    def setUp(self):
        super().setUp()
        self.root = pathlib.Path(
            self.enterContext(tempfile.TemporaryDirectory())
        )
        self.jma = self.root / "jma"
        self.jma.mkdir()
        with zipfile.ZipFile(self.jma / "code_p.zip", "w") as archive:
            archive.writestr("code_p.dat", _STATIONS.encode("ascii"))
        self.out = self.root / "replay"

    def test_search_form_names_one_minute(self):
        form = replay.search_form(datetime.datetime(2026, 7, 28, 16, 27))
        self.assertIn(("mode", "search"), form)
        for pair in (
            ("dateTimeF[]", "2026-07-28"),
            ("dateTimeF[]", "16:27"),
            ("dateTimeT[]", "2026-07-28"),
            ("dateTimeT[]", "16:27"),
        ):
            self.assertIn(pair, form)

    def test_find_reads_candidates(self):
        candidates = replay.find(
            _MINUTE, lambda url, form: _search(_ID, _OTHER_ID)
        )
        self.assertEqual(
            [candidate.id for candidate in candidates],
            [_ID, _OTHER_ID],
        )
        self.assertEqual(candidates[0].origin_time, "2026/01/01 12:00:58.3")
        self.assertEqual(candidates[0].magnitude, "7.7")

    def test_find_rejects_an_id_that_is_not_text(self):
        for quake_id in (None, 20260101120000):
            body = json.dumps({"res": [{**_hypocenter(), "id": quake_id}]})
            with self.assertRaisesRegex(replay.ReplayError, "search"):
                replay.find(_MINUTE, lambda url, form, body=body: body.encode())

    def test_find_raises_on_a_message(self):
        body = json.dumps({"res": "bad time", "str": ["bad time"]}).encode()
        with self.assertRaisesRegex(replay.ReplayError, "bad time"):
            replay.find(_MINUTE, lambda url, form: body)

    def test_read_event_reads_the_hypocenter(self):
        event = replay.read_event(_event([]))
        self.assertEqual(event.id, _ID)
        self.assertEqual(
            event.origin_time, datetime.datetime(2026, 1, 1, 12, 0, 58, 300000)
        )
        self.assertEqual(event.latitude, 39.8417)
        self.assertEqual(event.longitude, 143.157)
        self.assertEqual(event.depth, 19.0)
        self.assertEqual(event.magnitude, 7.7)

    def test_read_event_maps_class_symbols(self):
        symbols = ["1", "2", "3", "4", "A", "B", "C", "D", "7"]
        event = replay.read_event(
            _event([
                _record(f"765430{index}", symbol)
                for index, symbol in enumerate(symbols)
            ])
        )
        self.assertEqual(
            event.observations,
            tuple(
                (f"765430{index}", index + 1)
                for index in range(len(symbols))
            ),
        )

    def test_read_event_rejects_records_that_are_not_a_list(self):
        for records in ({}, ""):
            body = json.dumps({
                "res": {"hyp": [_hypocenter()], "int": records}
            }).encode("utf-8")
            with self.assertRaisesRegex(replay.ReplayError, "list"):
                replay.read_event(body)

    def test_read_event_counts_unknown_symbols(self):
        event = replay.read_event(
            _event([_record("7654321", "X"), _record("7654322", "3")])
        )
        self.assertEqual(event.unknown_classes, 1)
        self.assertEqual(event.observations, (("7654322", 3),))

    def test_read_event_rejects_a_depth_without_km(self):
        with self.assertRaisesRegex(replay.ReplayError, _ID):
            replay.read_event(_event([], depth=_SHALLOW))

    def test_read_event_rejects_a_repeated_station(self):
        with self.assertRaisesRegex(replay.ReplayError, "7654321"):
            replay.read_event(
                _event([_record("7654321", "3"), _record("7654321", "2")])
            )

    def test_quake_file_lists_stations_in_operation(self):
        event = replay.read_event(_event([]))
        stations = [
            _station("7654321", datetime.datetime(1996, 4, 1)),
            _station(
                "7654323",
                datetime.datetime(1996, 4, 1),
                datetime.datetime(2020, 1, 1),
            ),
            _station("7654324", datetime.datetime(2026, 6, 1)),
            bulletin.Station("7654325", "Test", 2100, 8340, None),
        ]
        quake = replay.quake_file(event, stations, _TODAY)
        self.assertEqual(quake["operating"], ["7654321"])

    def test_quake_file_counts_unmatched_observations(self):
        event = replay.read_event(
            _event([_record("7654321", "4"), _record("7654399", "2")])
        )
        stations = [_station("7654321", datetime.datetime(1996, 4, 1))]
        quake = replay.quake_file(event, stations, _TODAY)
        self.assertEqual(
            quake["observations"], [{"station": "7654321", "class": 4}]
        )
        self.assertEqual(quake["unmatched_stations"], 1)

    def test_quake_file_includes_the_start_and_excludes_the_end(self):
        event = replay.read_event(_event([]))
        stations = [
            _station("7654321", event.origin_time),
            _station(
                "7654322", datetime.datetime(1996, 4, 1), event.origin_time
            ),
        ]
        quake = replay.quake_file(event, stations, _TODAY)
        self.assertEqual(quake["operating"], ["7654321"])

    def test_quake_file_counts_an_unknown_symbol_only_as_unknown(self):
        event = replay.read_event(_event([_record("7654399", "X")]))
        stations = [_station("7654321", datetime.datetime(1996, 4, 1))]
        quake = replay.quake_file(event, stations, _TODAY)
        self.assertEqual(quake["unknown_classes"], 1)
        self.assertEqual(quake["unmatched_stations"], 0)

    def test_quake_file_lists_a_station_once(self):
        event = replay.read_event(_event([]))
        stations = [
            _station("7654321", datetime.datetime(1996, 4, 1)),
            _station("7654321", datetime.datetime(2000, 4, 1)),
        ]
        quake = replay.quake_file(event, stations, _TODAY)
        self.assertEqual(quake["operating"], ["7654321"])

    def test_quake_file_rejects_a_number_that_is_not_7_digits(self):
        event = replay.read_event(_event([]))
        stations = [_station("765432", datetime.datetime(1996, 4, 1))]
        with self.assertRaisesRegex(replay.ReplayError, "765432"):
            replay.quake_file(event, stations, _TODAY)

    def test_read_event_rejects_a_name_that_is_not_text(self):
        body = json.dumps({
            "res": {"hyp": [{**_hypocenter(), "name": None}], "int": []}
        }).encode("utf-8")
        with self.assertRaisesRegex(replay.ReplayError, "name"):
            replay.read_event(body)

    def test_read_event_rejects_a_magnitude_that_is_not_finite(self):
        with self.assertRaisesRegex(replay.ReplayError, "magnitude"):
            replay.read_event(_event([], magnitude="NaN"))

    def test_fetch_saves_no_response_for_another_quake(self):
        with self.assertRaisesRegex(replay.ReplayError, _OTHER_ID):
            replay.fetch(
                minute=None,
                event_id=_ID,
                jma=self.jma,
                out=self.out,
                post=lambda url, form: _event([], quake_id=_OTHER_ID),
                today=_TODAY,
            )
        self.assertFalse((self.out / "raw" / f"{_ID}.json").exists())

    def test_fetch_leaves_no_partial_files(self):
        replay.fetch(
            minute=None,
            event_id=_ID,
            jma=self.jma,
            out=self.out,
            post=lambda url, form: _event([]),
            today=_TODAY,
        )
        self.assertEqual(
            sorted(path.name for path in self.out.rglob("*")),
            [f"{_ID}.json", f"{_ID}.json", "raw"],
        )

    def test_fetch_leaves_no_partial_file_when_replacing_fails(self):
        blocked = self.out / f"{_ID}.json"
        blocked.mkdir(parents=True)
        (blocked / "kept").write_text("kept", encoding="ascii")
        with self.assertRaises(OSError):
            replay.fetch(
                minute=None,
                event_id=_ID,
                jma=self.jma,
                out=self.out,
                post=lambda url, form: _event([]),
                today=_TODAY,
            )
        self.assertEqual(list(self.out.glob("*.partial")), [])
        self.assertEqual(
            (blocked / "kept").read_text(encoding="ascii"), "kept"
        )

    def test_fetch_reports_a_broken_saved_response(self):
        saved = self.out / "raw" / f"{_ID}.json"
        saved.parent.mkdir(parents=True)
        response = json.loads(_event([]))
        other = json.loads(_event([], quake_id=_OTHER_ID))
        for text in (
            "{",
            json.dumps({"response": {}}),
            json.dumps({"response": response}),
            json.dumps({"retrieved": None, "response": response}),
            json.dumps({"retrieved": "2026-13-01", "response": response}),
            json.dumps({"retrieved": "2026-12-03", "response": other}),
        ):
            saved.write_text(text, encoding="ascii")
            with self.assertRaisesRegex(replay.ReplayError, "delete it"):
                replay.fetch(
                    minute=None,
                    event_id=_ID,
                    jma=self.jma,
                    out=self.out,
                    post=_failing_post,
                )

    def test_main_reports_a_broken_station_list(self):
        replay.fetch(
            minute=None,
            event_id=_ID,
            jma=self.jma,
            out=self.out,
            post=lambda url, form: _event([]),
            today=_TODAY,
        )
        (self.jma / "code_p.zip").write_bytes(b"not a zip file")
        with self.assertLogs("training.replay", "ERROR") as logs:
            status = replay.main(
                ["--id", _ID, "--jma", str(self.jma), "--out", str(self.out)]
            )
        self.assertEqual(status, 1)
        self.assertIn("code_p.zip", logs.output[0])

    def test_fetch_stops_on_several_candidates(self):
        with self.assertRaisesRegex(
            replay.ReplayError, f"{_ID}.*{_OTHER_ID}"
        ):
            replay.fetch(
                minute=_MINUTE,
                event_id=None,
                jma=self.jma,
                out=self.out,
                post=lambda url, form: _search(_ID, _OTHER_ID),
            )

    def test_fetch_stops_without_candidates(self):
        with self.assertRaisesRegex(replay.ReplayError, "no quake"):
            replay.fetch(
                minute=_MINUTE,
                event_id=None,
                jma=self.jma,
                out=self.out,
                post=lambda url, form: _search(),
            )

    def test_fetch_reuses_the_saved_response(self):
        replay.fetch(
            minute=None,
            event_id=_ID,
            jma=self.jma,
            out=self.out,
            post=lambda url, form: _event([_record("7654321", "4")]),
            today=_TODAY,
        )
        path = replay.fetch(
            minute=None,
            event_id=_ID,
            jma=self.jma,
            out=self.out,
            post=_failing_post,
            today=datetime.date(2027, 1, 1),
        )
        quake = json.loads(path.read_text(encoding="ascii"))
        self.assertEqual(
            quake["observations"], [{"station": "7654321", "class": 4}]
        )
        self.assertTrue(quake["source"].endswith("retrieved 2026-12-03"))

    def test_main_writes_the_quake_file(self):
        replay.fetch(
            minute=None,
            event_id=_ID,
            jma=self.jma,
            out=self.out,
            post=lambda url, form: _event([
                _record("7654322", "B"),
                _record("7654321", "2"),
                _record("7654323", "4"),
                _record("7654399", "X"),
            ]),
            today=_TODAY,
        )
        (self.out / f"{_ID}.json").unlink()
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            status = replay.main(
                ["--id", _ID, "--jma", str(self.jma), "--out", str(self.out)]
            )
        self.assertEqual(status, 0)
        self.assertEqual(printed.getvalue(), f"{self.out / f'{_ID}.json'}\n")
        quake = json.loads(
            (self.out / f"{_ID}.json").read_text(encoding="ascii")
        )
        self.assertEqual(
            quake,
            {
                "format": "shindo-est-quake-1",
                "id": _ID,
                "origin_time": "2026-01-01T12:00:58.3+09:00",
                "epicenter_name": "Test sea",
                "hypocenter": {
                    "latitude": 39.8417,
                    "longitude": 143.157,
                    "depth": 19.0,
                    "magnitude": 7.7,
                },
                "source": (
                    "Japan Meteorological Agency, Seismic Intensity Database"
                    " (https://www.data.jma.go.jp/eqdb/data/shindo/),"
                    " retrieved 2026-12-03"
                ),
                "operating": ["7654321", "7654322"],
                "observations": [
                    {"station": "7654321", "class": 2},
                    {"station": "7654322", "class": 6},
                ],
                "unmatched_stations": 1,
                "unknown_classes": 1,
            },
        )

    def test_main_rejects_an_id_that_is_not_14_digits(self):
        with self.assertLogs("training.replay", "ERROR") as logs:
            status = replay.main(
                ["--id", "../x", "--jma", str(self.jma), "--out", str(self.out)]
            )
        self.assertEqual(status, 1)
        self.assertIn("14-digit", logs.output[0])


if __name__ == "__main__":
    unittest.main()
