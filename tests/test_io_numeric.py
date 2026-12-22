"""JSON evidence readers must reject float values that cannot be finite."""

import tempfile
import unittest
from pathlib import Path

from asterion.artifacts.io import read_json, read_json_lines
from asterion.contracts.errors import IntegrityError


class JsonNumericTests(unittest.TestCase):
    def test_overflowing_exponents_are_not_valid_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "evidence.json"
            for reader in (read_json, read_json_lines):
                for value in ("1e309", "-1e309", "NaN", "Infinity"):
                    with self.subTest(reader=reader.__name__, value=value):
                        path.write_text('{"sample":{"metric":' + value + "}}\n")
                        with self.assertRaises(IntegrityError):
                            reader(path)

    def test_finite_exponents_and_integer_counts_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "evidence.json"
            path.write_text('{"metric":1.25e-8,"count":9007199254740993}\n')
            expected = {"metric": 1.25e-8, "count": 9007199254740993}
            self.assertEqual(read_json(path), expected)
            self.assertEqual(read_json_lines(path), [expected])
