import math
import unittest

import torch

from _target import load

pairwise_reward_loss = load("10_reward_model").pairwise_reward_loss


class RewardModelTests(unittest.TestCase):
    def test_fixed_margin_and_gradient_directions(self):
        chosen = torch.tensor([1.], requires_grad=True)
        rejected = torch.tensor([0.], requires_grad=True)
        margin = torch.tensor([1.], requires_grad=True)
        loss = pairwise_reward_loss(chosen, rejected, margin)
        torch.testing.assert_close(loss, torch.tensor(math.log(2)))
        loss.backward()
        torch.testing.assert_close(chosen.grad, torch.tensor([-.5]))
        torch.testing.assert_close(rejected.grad, torch.tensor([.5]))
        self.assertIsNone(margin.grad)

    def test_large_score_gaps_stay_finite(self):
        loss = pairwise_reward_loss(torch.tensor([-1000., 1000.]), torch.zeros(2))
        torch.testing.assert_close(loss, torch.tensor(500.))
