import math
import unittest

import torch

from _target import load

pairwise_reward_loss = load("16_reward_model").pairwise_reward_loss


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

    def test_verifier_error_denominators_and_signed_bias(self):
        audit = load("16_reward_model").verifier_audit
        truth = torch.tensor([True, True, False, False, False])
        accepted = torch.tensor([True, False, True, True, False])
        fpr, fnr, bias = audit(truth, accepted)
        torch.testing.assert_close(torch.stack((fpr, fnr, bias)), torch.tensor([2/3, .5, .2]))
        self.assertTrue(audit(truth[:2], accepted[:2])[0].isnan())
        self.assertTrue(audit(truth[2:], accepted[2:])[1].isnan())
