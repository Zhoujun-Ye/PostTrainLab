import unittest

import torch

from _target import load

gae = load("04_gae").gae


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

    def test_explicit_horizons_reconstruct_lambda_return(self):
        n_step = load("04_gae").n_step_returns
        rewards = torch.tensor([[1., 2., 3.], [1., 2., 3.]])
        values = torch.tensor([[0., 4., 12., 10.]] * 2, requires_grad=True)
        done = torch.tensor([[False, True, False], [False, False, False]])
        args = rewards, values, done, .5
        one, two, full = (n_step(*args, n) for n in (1, 2, 5))
        torch.testing.assert_close(two, torch.tensor([[2., 2., 8.], [5., 6., 8.]]))
        torch.testing.assert_close(full, torch.tensor([[2., 2., 8.], [4., 6., 8.]]))
        self.assertFalse(full.requires_grad)
        for lam in (0., .4, 1.):
            _, targets = gae(*args, lam)
            torch.testing.assert_close(targets, (1-lam)*one + lam*(1-lam)*two + lam**2*full)
        with self.assertRaises(ValueError):
            n_step(*args, 0)
