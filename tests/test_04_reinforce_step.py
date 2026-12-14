import unittest

import torch

from _rollout_checks import RolloutChecks
from _target import load

step = load("04_reinforce_step").reinforce_step


class UpdateTests(RolloutChecks, unittest.TestCase):
    algorithm = "reinforce"
    update = staticmethod(step)

    def test_no_group_baseline_required(self):
        out = self.update(self.actor, self.opt, self.prompts, lambda *_: self.scores[:, :1],
                          torch.Generator().manual_seed(3), group_size=1, max_new_tokens=2)
        self.assertEqual(out["ids"].shape, (2, 1, 2))
