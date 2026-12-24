"""JSON evidence readers must reject float values that cannot be finite."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from asterion.artifacts.io import read_json, read_json_lines
from asterion.contracts.errors import IntegrityError


class TestJsonNumeric(unittest.TestCase):
    def test_overflowing_exponents_are_not_valid_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "evidence.json"
            for reader in (read_json, read_json_lines):
                for value in ("1e309", "-1e309", "NaN", "Infinity"):
                    with self.subTest(reader=reader.__name__, value=value):
                        path.write_text('{"sample":{"metric":' + value + "}}\n")
                        with self.assertRaises(IntegrityError):
                            reader(path)

    def test_duplicate_fields_cannot_override_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "evidence.json"
            for reader in (read_json, read_json_lines):
                for data in ('{"pass":false,"pass":true}', '{"a":{"n":1,"n":2}}'):
                    with self.subTest(reader=reader.__name__, data=data):
                        path.write_text(data + "\n")
                        with self.assertRaisesRegex(IntegrityError, "duplicate"):
                            reader(path)

    def test_finite_exponents_and_integer_counts_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "evidence.json"
            path.write_text('{"metric":1.25e-8,"count":9007199254740993}\n')
            expected = {"metric": 1.25e-8, "count": 9007199254740993}
            self.assertEqual(read_json(path), expected)
            self.assertEqual(read_json_lines(path), [expected])

    @unittest.skipUnless(hasattr(os, "mkfifo"), "POSIX FIFO required")
    def test_evidence_readers_reject_fifo_without_waiting_for_writer(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fifo"
            os.mkfifo(path)
            for reader in ("read_json", "read_json_lines"):
                code = (
                    f"from pathlib import Path; from asterion.artifacts.io import {reader}"
                    "\nfrom asterion.contracts.errors import IntegrityError"
                    f"\ntry: {reader}(Path({str(path)!r}))"
                    "\nexcept IntegrityError: pass"
                    "\nelse: raise AssertionError('FIFO accepted')"
                )
                with self.subTest(reader=reader):
                    completed = subprocess.run(
                        [sys.executable, "-c", code], capture_output=True, timeout=3
                    )
                    self.assertEqual(completed.returncode, 0, completed.stderr.decode())
