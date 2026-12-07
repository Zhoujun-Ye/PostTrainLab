import unittest

import torch

from _target import load

topic = load("16_agentic_values")


class AgenticValueTests(unittest.TestCase):
    def test_truncation_bootstraps_without_importing_the_next_episode(self):
        rewards = torch.tensor([[1., 2., 3., 4.]])
        values = torch.zeros(1, 4, requires_grad=True)
        next_values = torch.tensor([[2., 4., 100., 6.]])
        terminal = torch.tensor([[False, False, True, False]])
        truncated = torch.tensor([[False, True, False, False]])
        advantage, target = topic.turn_gae(rewards, values, next_values, terminal, truncated, gamma=.5, lam=.5)
        torch.testing.assert_close(advantage, torch.tensor([[3., 4., 3., 7.]]))
        torch.testing.assert_close(target, advantage)
        self.assertFalse(advantage.requires_grad)
        self.assertFalse(target.requires_grad)

    def test_vine_averages_valid_continuations_per_prefix(self):
        returns = torch.tensor([[1., 0., 7.], [1., 1., 0.]], requires_grad=True)
        mask = torch.tensor([[True, True, False], [True, True, True]])
        values = topic.vine_prefix_values(returns, mask)
        torch.testing.assert_close(values, torch.tensor([.5, 2 / 3]))
        self.assertFalse(values.requires_grad)

    def test_actor_and_critic_can_use_different_lambdas(self):
        rewards = torch.tensor([[0., 2.]])
        values = torch.tensor([[1., 1.]], requires_grad=True)
        next_values = torch.tensor([[1., 99.]])
        terminal = torch.tensor([[False, True]])
        actor, targets = topic.split_actor_critic_targets(
            rewards, values, next_values, terminal, torch.zeros_like(terminal), gamma=.5, actor_lam=0.,
        )
        torch.testing.assert_close(actor, torch.tensor([[-.5, 1.]]))
        torch.testing.assert_close(targets, torch.tensor([[1., 2.]]))
        self.assertFalse(actor.requires_grad)
        self.assertFalse(targets.requires_grad)
