import unittest

import _paths  # noqa: F401
import warnings

import numpy as np

from metrics import calc_metric


class MetricTests(unittest.TestCase):
    def test_constant_series(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for gt, pred in [([1, 2], [1, 1]), ([1, 1], [1, 2]), ([1], [1])]:
                self.assertTrue(np.isnan(calc_metric(gt, pred)[3]))

    def test_offset_preserves_correlation_but_changes_r2(self):
        mae, rmse, r2, rsq = calc_metric([1, 2, 3], [3, 4, 5])
        self.assertEqual((mae, rmse, r2), (2, 2, -5))
        self.assertAlmostEqual(rsq, 1)
