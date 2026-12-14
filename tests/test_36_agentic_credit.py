import unittest

import torch

from _target import load

topic = load("36_agentic_credit")


class AgenticCreditTests(unittest.TestCase):
    def test_tree_parent_weights_leaves_not_children_equally(self):
        leaves = torch.tensor([[1., 9., 9.], [0., 0., 0.]], requires_grad=True)
        mask = torch.tensor([[True, False, False], [True, True, True]])
        credit = topic.tree_branch_advantages(leaves, mask)
        torch.testing.assert_close(credit, torch.tensor([.75, -.25]))
        self.assertFalse(credit.requires_grad)

    def test_gigpo_groups_within_a_task_and_keeps_singleton_episode_credit(self):
        returns = torch.tensor([[[2., 9.], [4., 0.]], [[100., 9.], [20., 0.]]], requires_grad=True)
        anchors = torch.tensor([[[7, 8], [7, -1]], [[7, 8], [9, -1]]])
        mask = anchors != -1
        episode = torch.tensor([[.5, -.5], [1., -1.]], requires_grad=True)
        credit = topic.gigpo_advantages(returns, anchors, mask, episode, step_weight=.75, std_eps=.25)
        torch.testing.assert_close(credit, torch.tensor([[[-.1, .5], [.1, 0.]], [[1., 1.], [-1., 0.]]]))
        self.assertFalse(credit.requires_grad)

    def test_equal_visits_have_no_local_credit(self):
        returns = torch.full((1, 1, 10), .1)
        anchors = torch.zeros_like(returns, dtype=torch.long)
        credit = topic.gigpo_advantages(returns, anchors, anchors == 0, torch.zeros(1, 1), 1.)
        torch.testing.assert_close(credit, torch.zeros_like(returns), atol=0., rtol=0.)
