import math
import unittest

import torch

from _target import load

topic = load("15_grpo")
group_advantages = topic.group_advantages
grpo_loss = topic.grpo_loss


class GRPOTests(unittest.TestCase):
    def test_baseline_k2_is_a_separate_differentiable_penalty(self):
        new = torch.tensor([[[-1., -2.], [-3., float("nan")]]], requires_grad=True)
        old = new.detach().clone().requires_grad_()
        ref = torch.full_like(new, -1., requires_grad=True)
        adv = torch.tensor([[1., -1.]], requires_grad=True)
        loss = topic.reinforce_plus_plus_baseline_loss(new, old, ref, new.isfinite(), adv, .2, .4)
        torch.testing.assert_close(loss, torch.tensor(.45))
        loss.backward()
        torch.testing.assert_close(new.grad, torch.tensor([[[-.25, -.35], [.1, 0.]]]))
        self.assertTrue(all(t.grad is None for t in (old, ref, adv)))

    def test_group_population_statistics_and_detach(self):
        rewards = torch.tensor([[0., 2.], [9., 9.]], requires_grad=True)
        advantages = group_advantages(rewards, std_eps=.25)
        torch.testing.assert_close(advantages, torch.tensor([[-.8, .8], [0., 0.]]))
        self.assertFalse(advantages.requires_grad)

    def test_singleton_groups(self):
        torch.testing.assert_close(group_advantages(torch.tensor([[3.], [4.]])), torch.zeros(2, 1))

    def test_clips_per_token_and_weights_each_response_equally(self):
        old = torch.full((1, 2, 3), -2., requires_grad=True)
        ratios = torch.tensor([[[1.5, .5, 4.], [.5, 4., 4.]]])
        new = (old.detach() + ratios.log()).requires_grad_()
        mask = torch.tensor([[[True, True, False], [True, False, False]]])
        advantages = torch.tensor([[1., -1.]], requires_grad=True)
        loss = grpo_loss(new, old, mask, advantages, clip_eps=.2)
        torch.testing.assert_close(loss, torch.tensor(-.025))
        loss.backward()
        torch.testing.assert_close(new.grad, torch.tensor([[[0., -.125, 0.], [0., 0., 0.]]]))
        self.assertIsNone(old.grad)
        self.assertIsNone(advantages.grad)


class RLOOTests(unittest.TestCase):
    def test_leave_one_out_uses_only_other_responses(self):
        rewards = torch.tensor([[1., 4., 7.], [9., 9., 9.]], requires_grad=True)
        advantages = topic.rloo_advantages(rewards)
        torch.testing.assert_close(advantages, torch.tensor([[-4.5, 0., 4.5], [0., 0., 0.]]))
        self.assertFalse(advantages.requires_grad)

    def test_requires_multiple_responses_per_prompt(self):
        with self.assertRaises(ValueError):
            topic.rloo_advantages(torch.tensor([[3.], [4.]]))

    def test_loss_uses_sequence_sums_and_detaches_advantages(self):
        log_probs = torch.tensor([[[-1., -3., math.nan], [-2., math.inf, math.nan]]], requires_grad=True)
        mask = torch.tensor([[[True, True, False], [True, False, False]]])
        advantages = torch.tensor([[2., -2.]], requires_grad=True)
        loss = topic.rloo_loss(log_probs, mask, advantages)
        torch.testing.assert_close(loss, torch.tensor(2.))
        loss.backward()
        torch.testing.assert_close(log_probs.grad, torch.tensor([[[-1., -1., 0.], [1., 0., 0.]]]))
        self.assertIsNone(advantages.grad)


class ReinforcePlusPlusTests(unittest.TestCase):
    def test_reward_to_go_normalizes_all_valid_tokens_in_one_batch(self):
        rewards = torch.tensor([[[-2., math.nan, -2., 4.]], [[math.inf, 6., math.nan, math.nan]]],
                               requires_grad=True)
        mask = torch.tensor([[[True, False, True, True]], [[False, True, False, False]]])
        advantages = topic.reinforce_plus_plus_advantages(rewards, mask, std_eps=.25)
        # Valid returns are [0, 2, 4, 6], even though group size is one.
        expected = torch.tensor([[[-3., 0., -1., 1.]], [[0., 3., 0., 0.]]]) / (math.sqrt(5) + .25)
        torch.testing.assert_close(advantages, expected)
        self.assertFalse(advantages.requires_grad)

    def test_constant_returns_have_exact_zero_advantages(self):
        for batch_size in (1, 7):
            with self.subTest(batch_size=batch_size):
                rewards = torch.full((batch_size, 1, 1), .1)
                advantages = topic.reinforce_plus_plus_advantages(rewards, torch.ones_like(rewards, dtype=torch.bool))
                torch.testing.assert_close(advantages, torch.zeros_like(rewards), rtol=0, atol=0)

    def test_clipped_actor_uses_per_token_credit_and_masks_gradients(self):
        old = torch.full((1, 2, 3), -2., requires_grad=True)
        ratios = torch.tensor([[[1.5, .5, math.nan], [.5, math.inf, math.nan]]])
        new = (old.detach() + ratios.log()).requires_grad_()
        mask = torch.tensor([[[True, True, False], [True, False, False]]])
        advantages = torch.tensor([[[1., -1., math.nan], [2., math.nan, math.nan]]], requires_grad=True)
        loss = topic.reinforce_plus_plus_loss(new, old, mask, advantages, clip_eps=.2)
        torch.testing.assert_close(loss, torch.tensor(-.6))
        loss.backward()
        torch.testing.assert_close(new.grad, torch.tensor([[[0., 0., 0.], [-.5, 0., 0.]]]))
        self.assertIsNone(old.grad)
        self.assertIsNone(advantages.grad)

    def test_baseline_centers_prompt_groups_but_uses_one_global_std(self):
        rewards = torch.tensor([[0., 2.], [6., 12.]], requires_grad=True)
        advantages = topic.reinforce_plus_plus_baseline_advantages(rewards, std_eps=.25)
        expected = torch.tensor([[-1., 1.], [-3., 3.]]) / (math.sqrt(5) + .25)
        torch.testing.assert_close(advantages, expected)
        self.assertFalse(advantages.requires_grad)

    def test_baseline_requires_multiple_responses_per_prompt(self):
        with self.assertRaises(ValueError):
            topic.reinforce_plus_plus_baseline_advantages(torch.tensor([[3.], [4.]]))


class GroupDiagnosticTests(unittest.TestCase):
    def test_constant_decimal_rewards_have_exact_zero_advantage(self):
        r = torch.full((2, 7), .1)
        torch.testing.assert_close(topic.group_advantages(r), torch.zeros_like(r), atol=0, rtol=0)

    def test_padding_cannot_poison_actor_gradients(self):
        new = torch.tensor([[[-1., torch.nan], [-1., torch.inf]]], requires_grad=True)
        mask = torch.isfinite(new)
        loss = topic.grpo_loss(new, torch.full_like(new, -1.), mask, torch.tensor([[1., -1.]]), .2)
        self.assertEqual(loss.item(), 0.)
        loss.backward()
        torch.testing.assert_close(new.grad, torch.tensor([[[-.5, 0.], [.5, 0.]]]))
