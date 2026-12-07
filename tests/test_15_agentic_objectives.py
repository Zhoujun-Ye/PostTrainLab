import unittest

import torch

from _target import load

turn_gspo_loss = load("15_agentic_objectives").turn_gspo_loss


class AgenticObjectiveTests(unittest.TestCase):
    def test_observations_and_empty_turns_do_not_change_ratios(self):
        old = torch.full((1, 5), -3., requires_grad=True)
        new = (old.detach() + torch.tensor([[4., 500., .25, .5, 20.]]).log()).requires_grad_()
        mask = torch.tensor([[True, False, True, True, False]])
        turns = torch.tensor([[0, -1, 0, 1, -1]])
        credit = torch.tensor([[1., -1., 100.]], requires_grad=True)
        loss = turn_gspo_loss(new, old, mask, turns, credit, clip_eps=.2)
        torch.testing.assert_close(loss, torch.tensor(-.1))
        loss.backward()
        torch.testing.assert_close(new.grad, torch.tensor([[-.25, 0., -.25, 0., 0.]]))
        self.assertIsNone(old.grad)
        self.assertIsNone(credit.grad)
