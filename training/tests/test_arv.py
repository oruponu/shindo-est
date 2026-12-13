# Copyright 2026 oruponu
# SPDX-License-Identifier: MIT
"""Tests that ARVs are read from the ground data at the station meshes."""

import contextlib
import hashlib
import io
import pathlib
import tempfile
import unittest
import zipfile

from training import arv
from training import bulletin
from training import mesh
from training import sources

_MINUS_SIGMA = chr(0xFF0D) + chr(0x03C3)
_MEAN = chr(0x5E73) + chr(0x5747)
_HEADER = f'"MeshCode","{_MINUS_SIGMA}","{_MEAN}","Longuitude","Laitude"'
_STATIONS = (
    "7654321\tTest\t3520\t13900\t199604011200\t\n"
    "7654322\tOther\t3540\t13945\t199604011200\t\n"
    "7654323\tUnplaced\t0000\t00000\t199501179999\t199501189999\n"
)
_FIRST = "5339000011"
_SECOND = "5339460011"


def _station(number, latitude_minutes, longitude_minutes):
    return bulletin.Station(
        number=number,
        name="Test",
        latitude_minutes=latitude_minutes,
        longitude_minutes=longitude_minutes,
        period=None,
    )


class ArvTest(unittest.TestCase):

    def setUp(self):
        super().setUp()
        self.root = pathlib.Path(
            self.enterContext(tempfile.TemporaryDirectory())
        )

    def _zip(self, name, entries, encoding="utf-8"):
        path = self.root / name
        with zipfile.ZipFile(path, "w") as archive:
            for entry, text in entries.items():
                archive.writestr(entry, text.encode(encoding))
        return path

    def _cabinet_office(self, lines):
        text = "\r\n".join([_HEADER, *lines]) + "\r\n"
        return self._zip(
            arv.CABINET_OFFICE, {"to250mr3japan.csv": text}, "cp932"
        )

    def test_cabinet_office_uses_the_minus_sigma_column(self):
        path = self._cabinet_office([
            f'"{_FIRST}",0.310,0.229,139.0,35.3',
            f'"{_SECOND}",-0.150,0.229,139.7,35.6',
        ])

        table = arv.read_cabinet_office(path, {_FIRST, _SECOND})

        self.assertEqual(
            table,
            {
                _FIRST: round(10 ** (0.310 / 1.72), 3),
                _SECOND: round(10 ** (-0.150 / 1.72), 3),
            },
        )
        self.assertEqual(table, {_FIRST: 1.514, _SECOND: 0.818})

    def test_cabinet_office_skips_missing_values(self):
        path = self._cabinet_office([
            f'"{_FIRST}",,0.229,139.0,35.3',
            f'"{_SECOND}",nan,0.229,139.7,35.6',
            '"5339000012",inf,0.229,139.0,35.3',
            '"5339000021",0.1,0.229,139.0,35.3',
            '"5339000022"',
            f'"{_FIRST}9",0.1,0.229,139.0,35.3',
        ])

        table = arv.read_cabinet_office(
            path, {_FIRST, _SECOND, "5339000012", "5339000022"}
        )

        self.assertEqual(table, {})

    def test_cabinet_office_must_decode_as_cp932(self):
        path = self.root / arv.CABINET_OFFICE
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("to250mr3japan.csv", b'"MeshCode","\x85\x40"\r\n')

        with self.assertRaises(UnicodeDecodeError):
            arv.read_cabinet_office(path, {_FIRST})

    def test_cabinet_office_rejects_repeated_meshes(self):
        path = self._cabinet_office([
            f'"{_FIRST}",0.310,0.229,139.0,35.3',
            f'"{_FIRST}",0.320,0.229,139.0,35.3',
        ])

        with self.assertRaisesRegex(ValueError, _FIRST):
            arv.read_cabinet_office(path, {_FIRST})

    def test_zip_needs_one_csv(self):
        for entries in ({}, {"a.csv": "", "b.CSV": ""}):
            with self.subTest(entries=list(entries)):
                path = self._zip("ground.zip", {"readme.txt": "", **entries})
                with self.assertRaisesRegex(ValueError, "ground.zip"):
                    arv.read_cabinet_office(path, {_FIRST})

    def test_station_meshes_hold_the_stations(self):
        stations = [
            _station("7654321", 2120, 8340),
            _station("7654322", 2160, 8400),
        ]

        self.assertEqual(
            arv.station_meshes(stations),
            {
                "7654321": mesh.station_code(stations[0]),
                "7654322": mesh.station_code(stations[1]),
            },
        )

    def test_station_meshes_leave_out_stations_outside_the_meshes(self):
        stations = [_station("7654321", 2120, 8340), _station("7654322", 0, 0)]

        with self.assertLogs("training.arv", level="WARNING") as logs:
            meshes = arv.station_meshes(stations)

        self.assertEqual(list(meshes), ["7654321"])
        self.assertEqual(len(logs.output), 1)
        self.assertIn("7654322", logs.output[0])
        self.assertIn("outside the first-order meshes", logs.output[0])

    def test_station_meshes_reject_repeated_numbers(self):
        for stations in (
            [_station("7654321", 2120, 8340)] * 2,
            [_station("7654321", 0, 0), _station("7654321", 2120, 8340)],
        ):
            with self.subTest(stations=stations):
                with self.assertRaisesRegex(ValueError, "7654321"):
                    arv.station_meshes(stations)

    def test_station_arv_leaves_out_missing_meshes(self):
        meshes = {"7654321": _FIRST, "7654322": _SECOND}

        self.assertEqual(
            arv.station_arv(meshes, {_FIRST: 1.25}), {"7654321": 1.25}
        )

    def test_table_round_trips(self):
        table = {"7654322": 1.514, "7654321": 0.1 + 0.2}
        path = self.root / "arv.csv"

        arv.write_table(path, table)

        self.assertEqual(arv.read_table(path), table)
        self.assertEqual(
            path.read_text(encoding="ascii"),
            "number,arv\n7654321,0.30000000000000004\n7654322,1.514\n",
        )

    def test_read_table_rejects_other_files(self):
        path = self.root / "arv.csv"
        for text in (
            "number,value\n7654321,1.0\n",
            "number,arv\n7654321\n",
            "number,arv\n7654321,1.0,1.1\n",
            "number,arv\n7654321,\n",
            "number,arv\n7654321,x\n",
            "number,arv\n7654321,1.0\n7654321,1.1\n",
        ):
            with self.subTest(text=text):
                path.write_text(text, encoding="ascii")
                with self.assertRaises(ValueError):
                    arv.read_table(path)

    def _sources(self):
        jma = self.root / "jma"
        ground = self.root / "ground"
        jma.mkdir()
        ground.mkdir()
        with zipfile.ZipFile(jma / "code_p.zip", "w") as archive:
            archive.writestr("code_p.dat", _STATIONS.encode("ascii"))
        cabinet_office = self._cabinet_office(
            [f'"{_FIRST}",0.310,0.229,139.0,35.3']
        )
        cabinet_office.rename(ground / arv.CABINET_OFFICE)
        paths = [jma / "code_p.zip", ground / arv.CABINET_OFFICE]
        sums = "".join(
            f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n"
            for path in paths
        )
        return jma, ground, sums

    def test_cli_writes_the_table(self):
        jma, ground, sums = self._sources()
        (self.root / "SHA256SUMS").write_text(sums, encoding="ascii")
        out = self.root / "arv.csv"
        output = io.StringIO()

        with (
            contextlib.redirect_stdout(output),
            self.assertLogs("training.arv", level="WARNING") as logs,
        ):
            status = arv.main([
                "--sums", str(self.root / "SHA256SUMS"),
                "--jma", str(jma),
                "--ground", str(ground),
                "--out", str(out),
            ])

        self.assertEqual(status, 0)
        self.assertEqual(arv.read_table(out), {"7654321": 1.514})
        self.assertIn(
            str(arv.Coverage(stations=3, with_arv=1)), output.getvalue()
        )
        self.assertEqual(len(logs.output), 1)
        self.assertIn("7654323", logs.output[0])

    def test_cli_verifies_the_sources(self):
        jma, ground, sums = self._sources()
        lines = sums.splitlines(keepends=True)
        (self.root / "SHA256SUMS").write_text(
            "".join(lines[:1]), encoding="ascii"
        )
        out = self.root / "arv.csv"

        with self.assertLogs(level="ERROR") as logs:
            status = arv.main([
                "--sums", str(self.root / "SHA256SUMS"),
                "--jma", str(jma),
                "--ground", str(ground),
                "--out", str(out),
            ])

        self.assertEqual(status, 1)
        self.assertIn("SHA256SUMS", logs.output[0])
        self.assertFalse(out.exists())

    def test_uniform_table_gives_every_station_in_a_mesh_one(self):
        stations = [
            _station("7654321", 2120, 8340),
            _station("7654322", 2160, 8400),
            _station("7654323", 0, 0),
        ]

        with self.assertLogs("training.arv", level="WARNING"):
            table = arv.uniform_table(stations)

        self.assertEqual(table, {"7654321": 1.0, "7654322": 1.0})

    def _station_list(self):
        jma = self.root / "jma"
        jma.mkdir()
        path = jma / "code_p.zip"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("code_p.dat", _STATIONS.encode("ascii"))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        sums = self.root / "SHA256SUMS"
        sums.write_text(f"{digest}  code_p.zip\n", encoding="ascii")
        return jma, sums

    def test_build_uniform_does_not_need_the_ground_file(self):
        jma, sums = self._station_list()
        out = self.root / "arv-uniform.csv"

        with self.assertLogs("training.arv", level="WARNING"):
            coverage = arv.build_uniform(jma, out, sums)

        self.assertEqual(
            arv.read_table(out), {"7654321": 1.0, "7654322": 1.0}
        )
        self.assertEqual(coverage, arv.Coverage(stations=3, with_arv=2))

    def test_build_uniform_checks_the_station_list(self):
        jma, sums = self._station_list()
        zeros = "0" * 64
        sums.write_text(f"{zeros}  code_p.zip\n", encoding="ascii")
        out = self.root / "arv-uniform.csv"

        with self.assertRaises(sources.SourceError):
            arv.build_uniform(jma, out, sums)

        self.assertFalse(out.exists())

    def test_cli_uniform_writes_the_uniform_table(self):
        jma, sums = self._station_list()
        out = self.root / "arv-uniform.csv"
        output = io.StringIO()

        with (
            contextlib.redirect_stdout(output),
            self.assertLogs("training.arv", level="WARNING"),
        ):
            status = arv.main([
                "--uniform",
                "--sums", str(sums),
                "--jma", str(jma),
                "--ground", str(self.root / "missing"),
                "--out", str(out),
            ])

        self.assertEqual(status, 0)
        self.assertEqual(
            arv.read_table(out), {"7654321": 1.0, "7654322": 1.0}
        )
        self.assertIn(
            str(arv.Coverage(stations=3, with_arv=2)), output.getvalue()
        )

    def test_uniform_table_lives_beside_the_arv_table(self):
        self.assertEqual(arv.UNIFORM_TABLE.name, "arv-uniform.csv")
        self.assertEqual(arv.UNIFORM_TABLE.parent, arv.DEFAULT_TABLE.parent)


if __name__ == "__main__":
    unittest.main()
