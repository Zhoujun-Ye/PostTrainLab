import unittest

import torch

from _target import load

discounted_returns = load("01_returns").discounted_returns


class DiscountedReturnsTests(unittest.TestCase):
    def test_terminal_boundary_and_window_bootstrap(self):
        rewards = torch.tensor([[1., 2., 3.], [0., 1., 2.]], requires_grad=True)
        terminated = torch.tensor([[False, True, False], [False, False, True]])
        out = discounted_returns(rewards, terminated, torch.tensor([10., 100.]), gamma=.5)
        torch.testing.assert_close(out, torch.tensor([[2., 2., 8.], [1., 2., 2.]]))
        self.assertFalse(out.requires_grad)
