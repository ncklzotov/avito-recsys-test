import unittest
from math import log2

from metrics import evaluate


class MetricsTest(unittest.TestCase):
    def test_short_list(self):
        ndcg, recall = evaluate([7, 9], {9, 12})
        self.assertAlmostEqual(ndcg, 1 / (1 + log2(3)))
        self.assertEqual(recall, 0.5)
        self.assertEqual(evaluate([], {1}), (0, 0))

    def test_cutoffs(self):
        self.assertEqual(evaluate(list(range(101)), {10, 99, 100}), (0, 2 / 3))
        self.assertEqual(evaluate(list(range(10)), range(12)), (1, 10 / 12))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            evaluate([1, 1], {1})
        with self.assertRaises(ValueError):
            evaluate([], set())
