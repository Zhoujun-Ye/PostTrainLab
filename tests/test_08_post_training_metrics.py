import unittest

import torch

from _target import load

topic = load("08_post_training_metrics")


class MetricTests(unittest.TestCase):
    def test_without_replacement_and_prompt_average(self):
        passed = torch.tensor([[1, 0, 0, 0], [1, 1, 0, 0], [0]*4, [1]*4], dtype=torch.bool)
        for k, rates in [(1, [.25, .5, 0., 1.]), (2, [.5, 5/6, 0., 1.]), (4, [1., 1., 0., 1.])]:
            torch.testing.assert_close(topic.pass_at_k(passed, k), torch.tensor(rates, dtype=torch.float64))

    def test_coverage_can_rise_while_vote_fails(self):
        answers = torch.tensor([[7, 2, 2, 7], [8, 3, 8, 3]])
        gold = torch.tensor([7, 3])
        self.assertTrue(topic.pass_at_k(answers == gold[:, None], 3).eq(1).all())
        self.assertEqual(topic.majority_at_k(answers, gold, 3).tolist(), [False, False])
        self.assertEqual(topic.majority_at_k(answers, gold, 4).tolist(), [False, True])

    def test_invalid_k(self):
        ids = torch.ones(1, 3, dtype=torch.long)
        for k in (0, 4):
            with self.assertRaises(ValueError):
                topic.pass_at_k(ids.bool(), k)
            with self.assertRaises(ValueError):
                topic.majority_at_k(ids, ids[:, 0], k)
