import unittest

import torch

from _rollout_checks import RolloutChecks
from _target import load

step = load("21_dapo_step").dapo_step


class UpdateTests(RolloutChecks, unittest.TestCase):
    algorithm = "dapo"
    update = staticmethod(step)

    def test_empty_filter_skips_optimizer(self):
        self.scores = torch.full((2, 3), .1)
        self.opt = torch.optim.AdamW(self.actor.parameters(), lr=.1)
        result = self.run_batch()
        self.assertEqual(result["losses"].numel(), 0)
        self.assertFalse(self.opt.state)

    def test_refill_from_new_prompts_before_training(self):
        def reserve():
            yield torch.tensor([[2, 2]]), lambda *_: torch.tensor([[0., 1., 0.]])
            self.fail("Already filled the batch")
        result = self.run_batch(reserve=reserve())
        self.assertEqual(result["prompt_ids"].tolist(), [[1, 2], [2, 2]])
        self.assertTrue(result["advantages"][1].any())
        self.assertEqual(self.prompts.tolist(), [[1, 2], [2, 1]])

    def test_length_penalty_before_standardization(self):
        result = self.run_batch(length_window=3)
        scores = self.scores.detach() - result["mask"].sum(-1) / 3
        std, mean = torch.std_mean(scores, 1, correction=0, keepdim=True)
        expected = (scores - mean) / (std + 1e-6)
        torch.testing.assert_close(result["advantages"][:, :, 0], expected)

    def test_invalid_penalty_window(self):
        for window in (-1, .5, 4):
            with self.assertRaises(ValueError):
                self.run_batch(length_window=window)
