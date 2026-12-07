import unittest

import torch

from _target import load

gae = load("4_gae").gae


class GAETests(unittest.TestCase):
    def test_terminal_resets_trace_but_window_end_bootstraps(self):
        rewards = torch.tensor([[1., 2., 3.], [0., 1., 2.]])
        values = torch.tensor([[.5, 1.5, 10., 4.], [0., 0., 0., 0.]], requires_grad=True)
        terminated = torch.tensor([[False, True, False], [False, False, True]])
        advantages, targets = gae(rewards, values, terminated, gamma=.5, lam=.5)
        torch.testing.assert_close(advantages, torch.tensor([[1.375, .5, -5.], [.375, 1.5, 2.]]))
        torch.testing.assert_close(targets, torch.tensor([[1.875, 2., 5.], [.375, 1.5, 2.]]))
        self.assertFalse(advantages.requires_grad)
        self.assertFalse(targets.requires_grad)

    def test_lambda_zero_is_one_step(self):
        rewards = torch.tensor([[0., 3.]])
        values = torch.tensor([[1., 2., 4.]])
        advantages, targets = gae(rewards, values, torch.tensor([[False, False]]), gamma=.5, lam=0.)
        torch.testing.assert_close(advantages, torch.tensor([[0., 3.]]))
        torch.testing.assert_close(targets, torch.tensor([[1., 5.]]))
