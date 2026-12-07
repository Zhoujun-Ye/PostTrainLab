import unittest

import torch

from _target import load

reinforce_loss = load("3_reinforce").reinforce_loss


class ReinforceTests(unittest.TestCase):
    def test_terminal_reward_does_not_length_normalize(self):
        logs = torch.tensor([[-1., -2., -9.], [-4., -8., -9.]], requires_grad=True)
        mask = torch.tensor([[True, True, False], [True, False, False]])
        rewards = torch.tensor([1., 0.], requires_grad=True)
        loss = reinforce_loss(logs, mask, rewards, baseline=.25)
        torch.testing.assert_close(loss, torch.tensor(.625))
        loss.backward()
        torch.testing.assert_close(logs.grad, torch.tensor([[-.375, -.375, 0.], [.125, 0., 0.]]))
        self.assertIsNone(rewards.grad)

    def test_zero_reward_has_no_gradient_with_default_baseline(self):
        logs = torch.tensor([[-2.], [-5.]], requires_grad=True)
        loss = reinforce_loss(logs, torch.ones_like(logs, dtype=torch.bool), torch.tensor([1., 0.]))
        torch.testing.assert_close(loss, torch.tensor(1.))
        loss.backward()
        torch.testing.assert_close(logs.grad, torch.tensor([[-.5], [0.]]))
