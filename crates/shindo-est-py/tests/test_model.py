# Copyright 2026 oruponu
# SPDX-License-Identifier: MIT
"""Checks opening model files, their errors, station terms, and Hypocenter.

Uses the fixture models in tests/fixtures/bundle and
tests/fixtures/station-term-bundle, and temporary copies of them.
"""

import copy
import hashlib
import math
import pathlib
import pickle
import shutil
import tempfile
import unittest

import shindo_est
from tests import expected

_MODEL = expected.FIXTURES / "model.bin"
_STATION_TERM_MODEL = expected.STATION_TERM_FIXTURES / "model.bin"


class ModelTest(unittest.TestCase):

    def setUp(self):
        super().setUp()
        self.dir = pathlib.Path(
            self.enterContext(tempfile.TemporaryDirectory())
        )

    def write(self, name, data):
        path = self.dir / name
        path.write_bytes(data)
        return path

    def test_opens_a_path_given_as_str_or_pathlib(self):
        for path in [str(_MODEL), _MODEL]:
            with self.subTest(path=type(path).__name__):
                model = shindo_est.Model.open(path)
                self.assertEqual(model.model_id, "synthetic-fixture")

    def test_reads_bytes_and_bytearray(self):
        data = _MODEL.read_bytes()
        call = expected.calls()[0]
        for form in [bytes, bytearray]:
            with self.subTest(form=form.__name__):
                model = shindo_est.Model.from_bytes(form(data))
                self.assertEqual(model.model_id, "synthetic-fixture")
                prediction = model.predict(
                    expected.hypocenter(call),
                    call.site_latitude,
                    call.site_longitude,
                    call.site_arv,
                    offset=call.offset,
                )
                for name in expected.FLOAT_ARRAYS:
                    expected.assert_same_bits(
                        self,
                        getattr(prediction, name),
                        getattr(call, name),
                        f"{form.__name__}, {name}",
                    )

    def test_from_bytes_rejects_other_types(self):
        with self.assertRaises(TypeError):
            shindo_est.Model.from_bytes("text")

    def test_carries_the_manifest(self):
        model = shindo_est.Model.open(_MODEL)
        manifest = (expected.FIXTURES / "manifest.txt").read_text(
            encoding="utf-8"
        )
        self.assertEqual(model.manifest, manifest)

    def test_repr_names_the_model(self):
        model = shindo_est.Model.open(_MODEL)
        self.assertEqual(repr(model), "Model(model_id='synthetic-fixture')")

    def test_opens_a_path_with_japanese_characters(self):
        path = self.dir / "\u30e2\u30c7\u30eb.bin"
        shutil.copyfile(_MODEL, path)
        model = shindo_est.Model.open(path)
        self.assertEqual(model.model_id, "synthetic-fixture")

    def test_missing_file_raises_file_not_found_error(self):
        path = self.dir / "missing.bin"
        with self.assertRaises(FileNotFoundError) as context:
            shindo_est.Model.open(path)
        self.assertIn(str(path), str(context.exception))

    def test_directory_raises_os_error(self):
        with self.assertRaises(OSError) as context:
            shindo_est.Model.open(self.dir)
        self.assertNotIsInstance(context.exception, shindo_est.ModelFileError)
        self.assertIn(str(self.dir), str(context.exception))

    def test_other_files_raise_model_file_error(self):
        paths = [
            self.write("empty.bin", b""),
            expected.FIXTURES / "manifest.txt",
            self.write("zeros.bin", bytes(1 << 20)),
        ]
        for path in paths:
            with self.subTest(path=path.name):
                with self.assertRaises(shindo_est.ModelFileError) as context:
                    shindo_est.Model.open(path)
                message = str(context.exception)
                self.assertIn(str(path), message)
                self.assertIn("not a model file", message)

    def test_damaged_bytes_raise_model_file_error(self):
        data = bytearray(_MODEL.read_bytes())
        data[-1] ^= 0x01
        with self.assertRaises(shindo_est.ModelFileError) as context:
            shindo_est.Model.from_bytes(bytes(data))
        self.assertIn("checksum", str(context.exception))
        with self.assertRaises(shindo_est.ModelFileError):
            shindo_est.Model.from_bytes(b"hello")

    def test_errors_name_their_causes(self):
        # A felt probability above 1 in a file whose checksum still matches,
        # so that the error comes from the model, with its cause.
        data = bytearray(_MODEL.read_bytes())
        old = b"hurdle_felt_probability=0.35"
        start = data.index(old)
        data[start : start + len(old)] = b"hurdle_felt_probability=1.50"
        data[-32:] = hashlib.sha256(bytes(data[:-32])).digest()
        path = self.write("bad-hurdle.bin", bytes(data))
        message = (
            "the model file has an invalid model: the hurdle parameters are"
            " invalid"
        )
        with self.assertRaises(shindo_est.ModelFileError) as context:
            shindo_est.Model.from_bytes(bytes(data))
        self.assertEqual(str(context.exception), message)
        with self.assertRaises(shindo_est.ModelFileError) as context:
            shindo_est.Model.open(path)
        self.assertEqual(str(context.exception), f"{path}: {message}")

    def test_cannot_be_constructed_directly(self):
        with self.assertRaises(TypeError):
            shindo_est.Model()

    def test_is_not_picklable(self):
        model = shindo_est.Model.open(_MODEL)
        with self.assertRaises(TypeError):
            pickle.dumps(model)


class StationTermTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.model = shindo_est.Model.open(_STATION_TERM_MODEL)

    def assert_station_terms(self, model, cases):
        for number, term in cases:
            with self.subTest(number=number):
                expected.assert_same_bits(
                    self, [model.station_term(number)], [term], repr(number)
                )

    def test_comes_from_the_table(self):
        # The table of tests/fixtures/station-term-bundle/station_terms.csv,
        # and numbers it lacks.
        self.assert_station_terms(
            self.model,
            [
                ("9990001", 0.4),
                ("9990002", -0.3),
                ("0990003", 0.125),
                ("99900", -0.0),
                ("990003", 0.0),
                ("9990009", 0.0),
                ("", 0.0),
            ],
        )

    def test_number_can_be_given_by_keyword(self):
        expected.assert_same_bits(
            self,
            [self.model.station_term(number="0990003")],
            [0.125],
            "number=0990003",
        )

    def test_lookup_neither_trims_nor_normalizes(self):
        self.assert_station_terms(
            self.model,
            [
                (" 9990001", 0.0),
                ("9990001 ", 0.0),
                ("\uff19\uff19\uff19\uff10\uff10\uff10\uff11", 0.0),
            ],
        )

    def test_number_with_nul_has_no_station_term(self):
        # The whole string reaches the lookup, which would give 0.4 for the
        # part before the NUL.
        self.assert_station_terms(
            self.model, [("9990001\x00x", 0.0), ("\x00", 0.0)]
        )

    def test_number_with_a_lone_surrogate_raises(self):
        # The string has no UTF-8 form. Without the surrogate, the number
        # would be "9990001", whose station term is 0.4.
        with self.assertRaises(UnicodeEncodeError):
            self.model.station_term("9990001\ud800")

    def test_is_0_without_a_table(self):
        model = shindo_est.Model.open(_MODEL)
        self.assert_station_terms(
            model, [("9990001", 0.0), ("99900", 0.0), ("", 0.0)]
        )

    def test_rejects_numbers_that_are_not_str(self):
        # An int would lose the leading zeros of a number such as 0990003.
        for number in [9990001, 990003, b"9990001", None]:
            with self.subTest(number=number):
                with self.assertRaises(TypeError):
                    self.model.station_term(number)


class HypocenterTest(unittest.TestCase):

    def test_keeps_its_values(self):
        by_position = shindo_est.Hypocenter(35.02, 140.02, 80.0, 6.5)
        by_keyword = shindo_est.Hypocenter(
            latitude=35.02, longitude=140.02, depth=80.0, magnitude=6.5
        )
        for hypocenter in [by_position, by_keyword]:
            with self.subTest(hypocenter=hypocenter):
                self.assertEqual(hypocenter.latitude, 35.02)
                self.assertEqual(hypocenter.longitude, 140.02)
                self.assertEqual(hypocenter.depth, 80.0)
                self.assertEqual(hypocenter.magnitude, 6.5)

    def test_repr(self):
        hypocenter = shindo_est.Hypocenter(35.02, 140.02, 80.0, 6.5)
        self.assertEqual(
            repr(hypocenter),
            "Hypocenter(latitude=35.02, longitude=140.02, depth=80.0,"
            " magnitude=6.5)",
        )
        unknown_depth = shindo_est.Hypocenter(35.02, 140.02, math.nan, 6.5)
        self.assertIn("depth=nan", repr(unknown_depth))

    def test_is_immutable(self):
        hypocenter = shindo_est.Hypocenter(35.02, 140.02, 80.0, 6.5)
        with self.assertRaises(AttributeError):
            hypocenter.depth = 1.0

    def test_equals_a_hypocenter_with_the_same_values(self):
        hypocenter = shindo_est.Hypocenter(35.02, 140.02, 80.0, 6.5)
        same = shindo_est.Hypocenter(35.02, 140.02, 80.0, 6.5)
        self.assertEqual(hypocenter, same)
        self.assertEqual({hypocenter: "found"}[same], "found")
        others = [
            shindo_est.Hypocenter(35.03, 140.02, 80.0, 6.5),
            shindo_est.Hypocenter(35.02, 140.03, 80.0, 6.5),
            shindo_est.Hypocenter(35.02, 140.02, 81.0, 6.5),
            shindo_est.Hypocenter(35.02, 140.02, 80.0, 6.6),
            (35.02, 140.02, 80.0, 6.5),
        ]
        for other in others:
            with self.subTest(other=other):
                self.assertNotEqual(hypocenter, other)

    def test_zero_and_negative_zero_are_equal(self):
        surface = shindo_est.Hypocenter(35.02, 140.02, 0.0, 6.5)
        negative = shindo_est.Hypocenter(35.02, 140.02, -0.0, 6.5)
        self.assertEqual(surface, negative)
        self.assertEqual(hash(surface), hash(negative))

    def test_nan_is_unequal_as_in_a_float(self):
        unknown_depth = shindo_est.Hypocenter(35.02, 140.02, math.nan, 6.5)
        same = shindo_est.Hypocenter(35.02, 140.02, math.nan, 6.5)
        self.assertNotEqual(unknown_depth, same)
        self.assertNotEqual(unknown_depth, unknown_depth)
        # A set finds the same object by identity, as with a NaN float.
        self.assertIn(unknown_depth, {unknown_depth})

    def test_can_be_pickled_and_copied(self):
        hypocenters = [
            shindo_est.Hypocenter(35.02, 140.02, 80.0, 6.5),
            shindo_est.Hypocenter(35.02, 140.02, math.nan, 6.5),
            shindo_est.Hypocenter(35.02, 140.02, -0.0, 6.5),
        ]
        ways = {
            "pickle": lambda value: pickle.loads(pickle.dumps(value)),
            "copy": copy.copy,
            "deepcopy": copy.deepcopy,
        }
        for hypocenter in hypocenters:
            for name, way in ways.items():
                with self.subTest(hypocenter=hypocenter, way=name):
                    copied = way(hypocenter)
                    self.assertIs(type(copied), shindo_est.Hypocenter)
                    # Compared by repr, since a NaN value makes them unequal
                    # and -0.0 equals 0.0.
                    self.assertEqual(repr(copied), repr(hypocenter))


if __name__ == "__main__":
    unittest.main()
