import unittest

from posttrainlab.core.data import RLExample
from posttrainlab.environments.math.prepare_gsm8k import parse_gold, partition


class GSM8KTests(unittest.TestCase):
    def test_only_official_gold_is_used(self):
        self.assertEqual(parse_gold("A rationale containing 90\n#### -1,232.00"), -1232)
        self.assertIsNone(parse_gold("#### 0.25"))
        for text in ("There are 7.", "#### 3,12", "#### 2\nCorrection: 3"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_gold(text)

    def test_official_test_is_never_used_for_training_or_validation(self):
        train = [RLExample(str(i), s, i) for i, s in enumerate(("q", " Q ", "x", "y", "z"))]
        test = [RLExample("test", "X", 0)]
        splits = partition(train, test, seed=1, validation_size=1)
        self.assertEqual(splits, partition(train, test, seed=1, validation_size=1))
        self.assertEqual(splits["gsm8k_test"], test)
        self.assertEqual(len(splits["train"]), 2)
        self.assertEqual({r.id for r in splits["train"] + splits["validation"]}, {"0", "3", "4"})
