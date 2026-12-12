import unittest

import torch

from _target import load

topic = load("18_off_policy")


class CorrectionTests(unittest.TestCase):
    def test_factorization(self):
        new = torch.tensor([[-1., -4., torch.nan]], requires_grad=True)
        old = torch.tensor([[-2., -3., torch.nan]], requires_grad=True)
        rollout = torch.tensor([[-4., -1., torch.nan]], requires_grad=True)
        mask = torch.tensor([[True, True, False]])
        lag, engine = topic.log_ratio_parts(new, old, rollout, mask)
        torch.testing.assert_close(lag, torch.tensor([[1., -1., 0.]]))
        torch.testing.assert_close(lag + engine, torch.tensor([[3., -3., 0.]]))
        self.assertFalse(engine.requires_grad)
        lag.sum().backward()
        self.assertIsNone(old.grad)
        torch.testing.assert_close(new.grad, mask.float())

    def test_cap_is_not_a_clip_on_the_combined_ratio(self):
        old = torch.full((1, 4), -3., requires_grad=True)
        new = (old.detach() + torch.tensor([[1., 2., 1.5, torch.nan]]).log()).requires_grad_()
        rollout = (old.detach() - torch.tensor([[4., .5, 1., torch.nan]]).log()).requires_grad_()
        adv = torch.tensor([[1., 1., -1., torch.nan]], requires_grad=True)
        mask = torch.tensor([[True, True, True, False]])
        loss = topic.corrected_ppo_loss(new, old, rollout, mask, adv, .2, 2.)
        torch.testing.assert_close(loss, torch.tensor(-(2 + .6 - 1.5)/3))
        loss.backward()
        torch.testing.assert_close(new.grad, torch.tensor([[-2/3, 0., .5, 0.]]))
        for frozen in (old, rollout, adv):
            self.assertIsNone(frozen.grad)

    def test_empty_mask(self):
        x = torch.ones(1, 1, requires_grad=True)
        loss = topic.corrected_ppo_loss(x, x, x, x.bool().logical_not(), x, .2, 2.)
        self.assertEqual(loss.item(), 0.)
        loss.backward()
        self.assertEqual(x.grad.item(), 0.)
