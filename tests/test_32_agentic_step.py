import unittest

import torch

from _causal import TinyLM, check_replay

from _target import load

step = load("32_agentic_step").agentic_step


class EpisodeTests(unittest.TestCase):
    def reset(self):
        self.actions = []
        return 2

    def step(self, action):
        self.actions.append(action)
        if len(self.actions) == 1:
            return 1, 1., False, False
        return 0, 4., False, True

    def test_action_only_gradient_and_truncation(self):
        actor = torch.nn.Embedding(3, 3)
        actor.weight.data.zero_()
        opt = torch.optim.SGD(actor.parameters(), lr=1.)
        history, returns, loss = step(actor, opt, self, torch.Generator().manual_seed(3),
                                      max_turns=4, gamma=.5)
        a, b = self.actions
        self.assertEqual(history.tolist(), [[2, a, 1, b, 0]])
        torch.testing.assert_close(returns, torch.tensor([3., 4.]))
        torch.testing.assert_close(loss, 7 * torch.tensor(3.).log())
        expected = torch.zeros_like(actor.weight)
        expected[2] = -1.
        expected[2, a] += 3.
        expected[1] = -4/3
        expected[1, b] += 4.
        torch.testing.assert_close(actor.weight, expected)
        self.assertFalse(loss.requires_grad)

    def test_replay_preserves_observations(self):
        actor = TinyLM()
        opt = torch.optim.AdamW(actor.parameters(), lr=.01)
        history, returns, loss = step(actor, opt, self, torch.Generator().manual_seed(7),
                                      max_turns=4)
        check_replay(self, actor, history, 1)
        for t, (grad, prefix, _) in enumerate(actor.calls[:2]):
            self.assertFalse(grad)
            torch.testing.assert_close(prefix, history[:, :2*t+1])
        logits = actor.calls[-1][2][0, :4:2]
        expected = torch.nn.functional.cross_entropy(logits, history[0, 1::2], reduction='none')
        torch.testing.assert_close(loss, expected @ returns)

    def test_budget_stops_before_second_turn(self):
        model = TinyLM()
        opt = torch.optim.AdamW(model.parameters())
        history, returns, _ = step(model, opt, self, torch.Generator().manual_seed(2), max_turns=1)
        self.assertEqual(history.shape, (1, 3))
        self.assertEqual(returns.tolist(), [1.])
        self.assertEqual(len(self.actions), 1)

    def test_invalid_budget(self):
        actor = TinyLM()
        with self.assertRaises(ValueError):
            step(actor, torch.optim.SGD(actor.parameters(), lr=.1), self, torch.Generator(), max_turns=0)
