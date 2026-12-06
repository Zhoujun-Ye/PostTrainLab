import unittest

from posttrainlab.evaluation.compare import compare
from posttrainlab.evaluation.metrics import mcnemar_exact, mean_ci, pass_at_k, wilson


class StatisticsTest(unittest.TestCase):
    def test_wilson_reference_values(self):
        low, high = wilson(31, 32)
        self.assertAlmostEqual(low, 0.8426, places=3)
        self.assertAlmostEqual(high, 0.9945, places=3)
        self.assertEqual(wilson(0, 10)[0], 0.0)
        self.assertAlmostEqual(wilson(0, 10)[1], 0.2775, places=3)

    def test_pass_at_k(self):
        self.assertEqual(pass_at_k(8, 0, 1), 0.0)
        self.assertEqual(pass_at_k(8, 1, 8), 1.0)
        self.assertAlmostEqual(pass_at_k(8, 1, 1), 0.125)
        self.assertAlmostEqual(pass_at_k(4, 2, 2), 5 / 6)
        with self.assertRaises(ValueError):
            pass_at_k(4, 2, 5)

    def test_mcnemar_exact(self):
        self.assertEqual(mcnemar_exact(0, 0), 1.0)
        self.assertEqual(mcnemar_exact(5, 5), 1.0)
        self.assertAlmostEqual(mcnemar_exact(0, 6), 0.03125)
        self.assertEqual(mcnemar_exact(117, 5), mcnemar_exact(5, 117))
        self.assertLess(mcnemar_exact(5, 117), 1e-20)

    def test_mean_ci(self):
        mean, low, high = mean_ci([0.0, 1.0, 0.0, 1.0])
        self.assertEqual(mean, 0.5)
        self.assertLess(low, 0.5)
        self.assertGreater(high, 0.5)


class PairedTests(unittest.TestCase):
    def setUp(self):
        self.row = dict(split="validation", mode="greedy", id="q", sample=0, question="Q?", target=3)

    def test_requires_labels_and_matched_items(self):
        row = dict(self.row, correct=True)
        for other in (self.row, dict(row, sample=2), dict(row, target=4)):
            with self.subTest(other=other), self.assertRaises(ValueError):
                compare([row], [other])

    def test_greedy_and_samples(self):
        a = [dict(self.row, correct=False)] + [
            dict(self.row, mode="sample", sample=i, correct=False) for i in range(2)]
        b = [dict(r, correct=r["sample"] == 0) for r in a]
        report = compare(a, b)
        self.assertIn("gained=1 lost=0", report)
        self.assertIn("pass@1 n=1: 0.0% -> 50.0%", report)
        self.assertIn("pass@2 n=1: 0.0% -> 100.0%", report)
