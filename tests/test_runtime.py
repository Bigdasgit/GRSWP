import argparse
from pathlib import Path
import tempfile
import unittest

import _paths  # noqa: F401
from unittest.mock import patch

import cli
import logger


class RuntimeTests(unittest.TestCase):
    def test_positive_values(self):
        self.assertEqual(cli.positive_int("1"), 1)
        self.assertEqual(cli.positive_float("1e-3"), 0.001)
        for val in ("0", "-2"):
            for parse in (cli.positive_int, cli.positive_float):
                with self.assertRaises(argparse.ArgumentTypeError):
                    parse(val)

    def test_nonfinite_values(self):
        for val in ("nan", "inf", "-inf"):
            for parse in (cli.positive_float, cli.similarity_threshold):
                with self.assertRaises(argparse.ArgumentTypeError):
                    parse(val)

    def test_threshold_bounds(self):
        for val in ("0", "0.958", "1"):
            self.assertEqual(cli.similarity_threshold(val), float(val))
        for val in ("-0.1", "1.1"):
            with self.assertRaises(argparse.ArgumentTypeError):
                cli.similarity_threshold(val)

    def test_runs_in_the_same_second_have_distinct_names(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(logger, "LOGS_DIR", Path(tmp)):
            with patch.object(logger, "datetime") as clock:
                clock.now.return_value.strftime.return_value = "20260101_000000"
                first = logger.init_log("grswp", 1, 1, 0.01)
                second = logger.init_log("grswp", 1, 1, 0.01)
                self.assertNotEqual(first, second)
                self.assertTrue(first.exists() and second.exists())
