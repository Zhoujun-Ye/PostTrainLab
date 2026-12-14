import unittest

import torch

from _target import load

topic = load("12_kl_gradients")


class KLGradientTests(unittest.TestCase):
    def test_value_is_reverse_but_fixed_sample_gradient_is_forward(self):
        p = torch.tensor([[.6, .3, .1], [.2, .2, .6]], dtype=torch.float64)
        q = torch.tensor([[.2, .3, .5], [.3, .4, .3]], dtype=torch.float64)
        logits = p.log().requires_grad_()
        ref = q.log().requires_grad_()
        f, r, k3 = topic.kl_objectives(logits, ref)
        torch.testing.assert_close(f, (q * (q/p).log()).sum() / 2)
        torch.testing.assert_close(r, (p * (p/q).log()).sum() / 2)
        torch.testing.assert_close(k3, r)
        gap = (p/q).log()
        reverse_grad = p * (gap - (p*gap).sum(-1, keepdim=True)) / 2
        for loss, expected in [(f, (p-q)/2), (r, reverse_grad), (k3, (p-q)/2)]:
            grad, frozen = torch.autograd.grad(loss, (logits, ref), retain_graph=True, allow_unused=True)
            torch.testing.assert_close(grad, expected)
            self.assertIsNone(frozen)

    def test_reward_level_gradient_keeps_only_score_path(self):
        p = torch.tensor([[.6, .3, .1]])
        logits = p.log().requires_grad_()
        ref = torch.zeros_like(logits, requires_grad=True)
        loss = topic.reward_kl_surrogate(logits, ref)
        gap = (3*p).log()
        torch.testing.assert_close(loss, (p * gap * p.log()).sum())
        loss.backward()
        torch.testing.assert_close(logits.grad, p * (gap - (p*gap).sum()))
        self.assertIsNone(ref.grad)
