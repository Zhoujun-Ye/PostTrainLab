import unittest

import torch

from _target import load

topic = load("9_grpo")
group_advantages = topic.group_advantages
grpo_loss = topic.grpo_loss


class GRPOTests(unittest.TestCase):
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
