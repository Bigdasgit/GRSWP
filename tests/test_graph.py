import json
from pathlib import Path
import tempfile
import unittest

import _paths  # noqa: F401
from unittest.mock import patch

import numpy as np
import pandas as pd

from pretrain import graph_features as graph


class PressureViewTests(unittest.TestCase):
    def setUp(self):
        self.spec = pd.DataFrame({
            "Inflation Pressure": [30, 10, 20],
            "image_name": ["h", "l", "m"],
            "cond_feat": [[3], [1], [2]],
        })

    def views(self, names):
        features = {"l": [10], "m": [20], "h": [30]}
        return graph.build_views_per_spec_binned_mean(
            self.spec, {n: features[n] for n in names}
        )

    def test_pressure_order(self):
        np.testing.assert_equal(self.views("lmh"), [[10, 1], [20, 2], [30, 3]])

    def test_missing_low_does_not_displace_middle(self):
        np.testing.assert_equal(self.views("mh"), [[20, 2], [20, 2], [30, 3]])

    def test_middle_tie_prefers_lower_pressure(self):
        np.testing.assert_equal(self.views("lh"), [[10, 1], [10, 1], [30, 3]])

    def test_one_and_two_images(self):
        self.spec = self.spec.iloc[:2]
        np.testing.assert_equal(self.views("lh"), [[10, 1], [30, 3], [30, 3]])
        self.spec = self.spec.iloc[:1]
        np.testing.assert_equal(self.views("h"), [[30, 3]] * 3)

    def test_no_embeddings(self):
        with self.assertRaisesRegex(ValueError, "No valid images"):
            self.views("")


class GraphTests(unittest.TestCase):
    def test_importances(self):
        np.testing.assert_allclose(graph._normalize_importances([2, 3], 2), [0.4, 0.6])
        for bad in ([0, 0], [np.nan, 1], [np.inf, 1], [-1, 2], [2]):
            with self.assertRaises(ValueError):
                graph._normalize_importances(bad, 2)

    def test_degenerate_elbow(self):
        for matrix in (np.eye(2), np.eye(5)):
            with self.assertRaisesRegex(ValueError, "--threshold"):
                graph._elbow_from_similarity(matrix)

    def test_rf_only_reads_train(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv = root / "train.csv"
            schema = root / "columns.json"
            schema.write_text(json.dumps({"numerical_cols": ["width"], "nominal_cols": []}))
            pd.DataFrame({"width": [1, 2, 3, 4], "grip": [1, 2, 4, 8]}).to_csv(csv, index=False)
            with patch.multiple(
                graph, TRAIN_DATA=csv, SPEC_COLUMNS=schema,
                EDGE_PREPROCESSOR_PATH=root / "pre.joblib",
                RF_FEATURE_IMPORTANCE_PATH=root / "rf.npy",
            ), patch.object(pd, "read_csv", wraps=pd.read_csv) as read_csv:
                transform, weights = graph.compute_feature_importance()
                read_csv.assert_called_once_with(csv)
                np.testing.assert_allclose(weights, [1])
                np.testing.assert_allclose(transform.named_transformers_["num"].mean_, [2.5])
