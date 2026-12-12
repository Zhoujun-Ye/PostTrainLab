import unittest

import torch

from _target import load

topic = load("07_ppo")
ppo_policy_loss = topic.ppo_policy_loss
ppo_value_loss = topic.ppo_value_loss


class PPOTests(unittest.TestCase):
    def test_clipping_depends_on_sign_and_old_policy_is_fixed(self):
        old = torch.full((5,), -2., requires_grad=True)
        new = (old.detach() + torch.tensor([1.5, .5, 1.5, .5, 1.]).log()).requires_grad_()
        advantages = torch.tensor([1., 1., -1., -1., 2.], requires_grad=True)
        loss = ppo_policy_loss(new, old, advantages, clip_eps=.2)
        torch.testing.assert_close(loss, torch.tensor(-.28))
        loss.backward()
        torch.testing.assert_close(new.grad, torch.tensor([0., -.1, .3, 0., -.4]))
        self.assertIsNone(old.grad)
        self.assertIsNone(advantages.grad)

    def test_value_loss_uses_the_larger_error_and_masks_padding(self):
        values = torch.tensor([[1., 1., 9.]], requires_grad=True)
        old = torch.zeros_like(values, requires_grad=True)
        targets = torch.tensor([[2., -1., -1.]], requires_grad=True)
        loss = ppo_value_loss(values, old, targets, torch.tensor([[True, True, False]]), clip_eps=.2)
        torch.testing.assert_close(loss, torch.tensor(1.81))
        loss.backward()
        torch.testing.assert_close(values.grad, torch.tensor([[0., 1., 0.]]))
        self.assertIsNone(old.grad)
        self.assertIsNone(targets.grad)

    def test_entropy_uses_full_distribution_and_ignores_padding(self):
        logits = torch.tensor([[[3., 1.], [1., 1.], [torch.nan, torch.nan]]]).log().requires_grad_()
        entropy = topic.masked_entropy(logits, torch.tensor([[True, True, False]]))
        torch.testing.assert_close(entropy, torch.tensor(.62774116))
        entropy.backward()
        torch.testing.assert_close(logits.grad, torch.tensor([[[-.1029949, .1029949], [0., 0.], [0., 0.]]]))

    def test_outside_band_is_not_always_flat(self):
        old = torch.full((6,), -2.)
        new = (old + torch.tensor([1.5, .5, 1.5, .5, 1., 2.]).log()).requires_grad_()
        adv = torch.tensor([1., 1., -1., -1., -1., 0.])
        outside, flat = topic.clip_fractions(new, old, adv, .2)
        torch.testing.assert_close(outside, torch.tensor(5/6))
        torch.testing.assert_close(flat, torch.tensor(2/6))
        gradient, = torch.autograd.grad(ppo_policy_loss(new, old, adv, .2), new)
        torch.testing.assert_close(flat, ((gradient == 0) & (adv != 0)).float().mean())

    def test_forbidden_token_has_no_entropy_or_gradient(self):
        logits = torch.tensor([[[0., -torch.inf]]], requires_grad=True)
        entropy = topic.masked_entropy(logits, torch.tensor([[True]]))
        self.assertEqual(entropy.item(), 0.)
        entropy.backward()
        torch.testing.assert_close(logits.grad, torch.zeros_like(logits))
