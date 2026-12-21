import math
import unittest

import torch

from _target import load

topic = load("20_rlvr_variants")


class RLVRVariantTests(unittest.TestCase):
    def test_dapo_group_selection(self):
        correct = torch.tensor([[True, False], [False, False], [True, True]])
        torch.testing.assert_close(topic.informative_groups(correct), torch.tensor([True, False, False]))

    def test_dapo_asymmetric_clip_and_valid_token_mean(self):
        old = torch.full((2, 2, 2), -2., requires_grad=True)
        new = (old.detach() + torch.tensor([[[1.5, .5], [.5, 4.]], [[2., 2.], [2., 2.]]]).log()).requires_grad_()
        mask = torch.tensor([[[True, True], [True, False]], [[True, True], [True, True]]])
        advantage = torch.tensor([[1., -1.], [3., 3.]], requires_grad=True)
        loss = topic.dapo_loss(new, old, mask, advantage, torch.tensor([True, False]), eps_low=.2, eps_high=.4)
        torch.testing.assert_close(loss, torch.tensor(-.36666667))
        loss.backward()
        torch.testing.assert_close(new.grad, torch.tensor([[[0., -1 / 6], [0., 0.]], [[0., 0.], [0., 0.]]]))
        self.assertIsNone(old.grad)
        self.assertIsNone(advantage.grad)

    def test_dapo_no_retained_groups(self):
        new = torch.zeros(1, 2, 1, requires_grad=True)
        loss = topic.dapo_loss(new, torch.zeros_like(new), torch.ones_like(new, dtype=torch.bool),
                               torch.ones(1, 2), torch.tensor([False]), eps_low=.2, eps_high=.4)
        self.assertEqual(loss.item(), 0.)
        loss.backward()
        torch.testing.assert_close(new.grad, torch.zeros_like(new))

    def test_dr_grpo_fixed_denominator(self):
        old = torch.full((1, 2, 3), -2., requires_grad=True)
        new = old.detach().clone().requires_grad_()
        mask = torch.tensor([[[True, False, False], [True, True, True]]])
        rewards = torch.tensor([[0., 2.]], requires_grad=True)
        loss = topic.dr_grpo_loss(new, old, mask, rewards, clip_eps=.2, max_completion_length=4)
        torch.testing.assert_close(loss, torch.tensor(-.25))
        loss.backward()
        torch.testing.assert_close(new.grad, torch.tensor([[[.125, 0., 0.], [-.125, -.125, -.125]]]))
        self.assertIsNone(rewards.grad)
        self.assertIsNone(old.grad)

    def test_gspo_paper_clip_range(self):
        new = torch.tensor([[.9], [1.1]]).log()
        loss = topic.gspo_loss(new, torch.zeros_like(new), torch.ones_like(new, dtype=torch.bool),
                               torch.tensor([-1., 1.]), clip_eps=(3e-4, 4e-4))
        torch.testing.assert_close(loss, torch.tensor((.9997 - 1.0004) / 2))

    def test_gspo_clips_one_ratio_per_sequence(self):
        old = torch.full((2, 3), -2., requires_grad=True)
        new = (old.detach() + torch.tensor([[4., .25, 4.], [.5, 4., 4.]]).log()).requires_grad_()
        mask = torch.tensor([[True, True, False], [True, False, False]])
        advantage = torch.tensor([1., -1.], requires_grad=True)
        loss = topic.gspo_loss(new, old, mask, advantage, clip_eps=.2)
        torch.testing.assert_close(loss, torch.tensor(-.1))
        loss.backward()
        torch.testing.assert_close(new.grad, torch.tensor([[-.25, -.25, 0.], [0., 0., 0.]]))
        self.assertIsNone(old.grad)
        self.assertIsNone(advantage.grad)

    def test_cispo_capped_sample_still_updates(self):
        new = torch.tensor([[-1., -2., -5.]], requires_grad=True)
        old = torch.tensor([[-3., -2. + math.log(2), -8.]], requires_grad=True)
        advantage = torch.tensor([[1., -1., 4.]], requires_grad=True)
        loss = topic.cispo_loss(new, old, torch.tensor([[True, True, False]]), advantage, max_ratio=2.)
        torch.testing.assert_close(loss, torch.tensor(.5))
        loss.backward()
        torch.testing.assert_close(new.grad, torch.tensor([[-1., .25, 0.]]))
        self.assertIsNone(old.grad)
        self.assertIsNone(advantage.grad)

    def test_soft_penalty_boundaries(self):
        lengths = torch.tensor([[0, 6, 7], [9, 10, 12]])
        penalties = topic.overlong_penalty(lengths, limit=10, window=4)
        torch.testing.assert_close(penalties, torch.tensor([[0., 0., -.25], [-.75, -1., -1.]]))
        for window in (0, 11):
            with self.assertRaises(ValueError):
                topic.overlong_penalty(lengths, 10, window)
