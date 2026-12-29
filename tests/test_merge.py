import unittest

import _paths  # noqa: F401

import pandas as pd

from build_ds_data import merge_data


class MergeTests(unittest.TestCase):
    def test_split_with_or_without_spec_is_unchanged(self):
        lookup = pd.DataFrame({"image_name": ["a"], "GT Spec Name": ["new"]})
        for extra in ({}, {"GT Spec Name": ["old"]}):
            split = pd.DataFrame({"image_name": ["a"], **extra})
            original = split.copy()
            result = merge_data(split, {"final_emb": {"new": [1, 2]}}, lookup)
            self.assertEqual(result.loc[0, "node_emb"], [1, 2])
            pd.testing.assert_frame_equal(split, original)

    def test_unmatched_image_still_fails(self):
        split = pd.DataFrame({"image_name": ["missing"]})
        lookup = pd.DataFrame({"image_name": ["a"], "GT Spec Name": ["new"]})
        with self.assertRaisesRegex(ValueError, "no node_emb"):
            merge_data(split, {"final_emb": {}}, lookup)
