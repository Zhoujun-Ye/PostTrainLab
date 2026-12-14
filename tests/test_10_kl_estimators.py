import math
import unittest

import torch

from _target import load

topic = load("10_kl_estimators")
sampled_kl = topic.sampled_kl
shape_token_rewards = topic.shape_token_rewards


class KLTests(unittest.TestCase):
    def test_orientation_nonnegative_k3_and_mask(self):
        log2 = math.log(2)
        p = torch.tensor([[-2., -2., -9.]], requires_grad=True)
        q = torch.tensor([[-2. + log2, -2. - log2, -1.]], requires_grad=True)
        k1, k3 = sampled_kl(p, q, torch.tensor([[True, True, False]]))
        torch.testing.assert_close(k1, torch.tensor([[-.69314718, .69314718, 0.]]))
        torch.testing.assert_close(k3, torch.tensor([[.30685282, .19314718, 0.]]))
        self.assertFalse(k1.requires_grad)
        self.assertFalse(k3.requires_grad)

    def test_k3_preserves_small_positive_values(self):
        p = torch.tensor([[-1.]], dtype=torch.float64)
        q = torch.tensor([[-.9999999]], dtype=torch.float64)
        _, k3 = sampled_kl(p, q, torch.tensor([[True]]))
        torch.testing.assert_close(k3, torch.tensor([[5.00000016e-15]], dtype=torch.float64),
                                   rtol=1e-7, atol=0.)

    def test_score_goes_to_last_valid_token_only(self):
        kl = torch.tensor([[1., 8., 2.], [3., 4., 5.]], requires_grad=True)
        scores = torch.tensor([2., 9.], requires_grad=True)
        mask = torch.tensor([[True, False, True], [False, False, False]])
        actual = shape_token_rewards(kl, scores, mask, beta=.5)
        torch.testing.assert_close(actual, torch.tensor([[-.5, 0., 1.], [0., 0., 0.]]))
        self.assertFalse(actual.requires_grad)

    def test_nonfinite_padding_is_not_a_reward(self):
        mask = torch.tensor([[True, False, False]])
        p = torch.tensor([[-1., torch.nan, -torch.inf]])
        for estimate in sampled_kl(p, torch.full_like(p, -1.), mask):
            torch.testing.assert_close(estimate, torch.zeros_like(p))
        rewards = shape_token_rewards(p, torch.tensor([1.]), mask, .5)
        torch.testing.assert_close(rewards, torch.tensor([[1.5, 0., 0.]]))

    def test_unused_nan_score_does_not_leak_into_empty_row(self):
        mask = torch.zeros(1, 2, dtype=torch.bool)
        result = shape_token_rewards(torch.ones(1, 2), torch.tensor([torch.nan]), mask, .1)
        torch.testing.assert_close(result, torch.zeros(1, 2))
