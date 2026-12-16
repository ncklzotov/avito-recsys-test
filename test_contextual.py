import unittest
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from choice_rank import predict_choice
from export_contextual import independent_lists, predict, score
from export_extra import merge
from temporal_rank import blend_components


class ContextualTests(unittest.TestCase):
    def test_blend_changes_only_the_specialist_for_unseen_items(self):
        x = {
            name: np.zeros(2)
            for name in ("links", "deep", "activity", "conversion", "net4", "net10")
        }
        x["known"] = np.array([True, False])
        x["unseen"] = np.array([12.0, 12.0])
        # Two probabilities of 1/2 give a joint probability of 1/4.
        expected = -np.log(3) / 4 + np.array([0.0, 3.0])
        np.testing.assert_allclose(blend_components(x)["blend"], expected)

    def test_missing_features_leave_no_score_directory(self):
        with TemporaryDirectory() as work:
            folder = Path(work)
            with self.assertRaises(FileNotFoundError):
                score(None, folder)
            self.assertFalse((folder / "scores").exists())

    def test_extra_preserves_empty_results_and_primary_rank_order(self):
        header = "request_id,item_ids\n"
        result = StringIO()
        counts = merge(
            StringIO(header + "r2,4 -3\n"),
            StringIO(header + "r1,\nr2,1 2\nr3,-5\n"),
            result,
        )
        self.assertEqual(counts, (1, 2))
        self.assertEqual(result.getvalue(), header + "r1,\nr2,4 -3\nr3,-5\n")
        with self.assertRaises(ValueError):
            merge(StringIO(header + "r2,4\n"), StringIO(header), StringIO())

    def test_equal_mixture_ties_and_short_group(self):
        rows = {
            "g": np.array([3, 5, 3, 3]),
            "i": np.array([9, 21, 8, 7]),
            "blend": np.array([1.0, 0.0, 3.0, 2.0]),
            "choice": np.array([4.0, 0.0, 2.0, 4.0]),
        }
        self.assertEqual(independent_lists(rows), {3: "7 8 9", 5: "21"})
        rows["choice"][2] = np.nan
        with self.assertRaises(ValueError):
            independent_lists(rows)

    def test_exactly_ten_best_with_stable_boundary(self):
        values = np.ones(12)
        rows = {
            "g": np.zeros(12),
            "i": np.arange(11, -1, -1),
            "blend": values,
            "choice": values,
        }
        self.assertEqual(independent_lists(rows), {0: "0 1 2 3 4 5 6 7 8 9"})

    def test_context_batch_does_not_split_large_group(self):
        g = np.repeat([10, 11, 12], [5, 50000, 13])
        seen = []

        def fake_choice(codes, group, keep, params):
            seen.extend(np.unique(group))
            return np.tile([0.0, 0.0, 0.0, 1e4], (len(group), 1))

        with patch("choice_rank.choice", side_effect=fake_choice):
            result = predict_choice(g, g, np.ones_like(g, dtype=bool), {})
        self.assertEqual(seen, [10, 11, 12])
        np.testing.assert_allclose(result, np.full(len(g), np.log(3)))

    def test_fail_before_inference_on_duplicates_or_missing_context(self):
        block = {
            "codes": np.zeros((2, 269), dtype=np.uint8),
            "g": np.ones(2),
            "i": np.array([15, 15]),
            "mask": np.array([True, False]),
        }
        with self.assertRaisesRegex(ValueError, "candidate order"):
            predict(block, None, {})
        block["i"][1] = 16
        with self.assertRaises(AssertionError):
            predict(block, None, {})
