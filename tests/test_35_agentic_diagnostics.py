import unittest

import torch

from _target import load

topic = load("35_agentic_diagnostics")


class AgenticDiagnosticTests(unittest.TestCase):
    def test_weights_match_autograd_on_the_same_transcripts(self):
        ids = torch.tensor([[0, -1, 2, 2, 2], [0, -1, -1, -1, -1]])
        mask = ids >= 0
        credit = torch.tensor([1., -1.], requires_grad=True)
        tokens, turns = topic.token_coefficients(mask, ids, credit)
        old = torch.full((2, 5), -2.)
        new = old.clone().requires_grad_()
        # At ratio one the unclipped objectives give independent gradient oracles.
        ratio = (new - old).exp()
        loss1 = -(ratio * credit[:, None])[mask].mean()
        segments = [(0, 0), (0, 2), (1, 0)]
        loss2 = -torch.stack([
            credit[b] * (new[b] - old[b])[ids[b] == turn].mean().exp()
            for b, turn in segments
        ]).mean()
        for weights, loss in [(tokens, loss1), (turns, loss2)]:
            self.assertFalse(weights.requires_grad)
            torch.testing.assert_close(weights, torch.autograd.grad(-loss, new)[0])
        tasks = torch.tensor([0, 1])
        torch.testing.assert_close(topic.task_shares(tokens, tasks, 3), torch.tensor([.8, .2, 0.]))
        torch.testing.assert_close(topic.task_shares(turns, tasks, 3), torch.tensor([2/3, 1/3, 0.]))

    def test_no_cancellation_and_no_actions(self):
        weights = torch.tensor([[.25], [-.25], [.5]])
        shares = topic.task_shares(weights, torch.tensor([0, 0, 1]), 2)
        torch.testing.assert_close(shares, torch.tensor([.5, .5]))
        ids = torch.full((2, 3), -1)
        for result in topic.token_coefficients(ids >= 0, ids, torch.ones(2)):
            torch.testing.assert_close(result, torch.zeros(2, 3))
            self.assertEqual(topic.task_shares(result, torch.tensor([1, 1]), 2).sum().item(), 0.)
