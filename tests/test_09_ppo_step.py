import math
import unittest

import torch

from _target import load

topic = load("09_ppo_step")


class TrainingStepTests(unittest.TestCase):
    def setUp(self):
        self.actor = torch.nn.Linear(3, 2, bias=False)
        self.critic = torch.nn.Linear(3, 1, bias=False)
        self.ref = torch.nn.Linear(3, 2, bias=False)
        with torch.no_grad():
            for model in (self.actor, self.critic, self.ref):
                model.weight.zero_()
        self.states = torch.eye(3).unsqueeze(0)
        self.opt = torch.optim.SGD([self.actor.weight, self.critic.weight], lr=.1)

    def run_step(self, verify, **kwargs):
        return topic.ppo_step(self.actor, self.critic, self.ref, self.opt, self.states,
                              verify, torch.Generator().manual_seed(7), **kwargs)

    def test_one_rollout_two_updates_and_frozen_reference(self):
        # Make a nonterminal first action and an EOS at the second step certain.
        with torch.no_grad():
            self.actor.weight.copy_(torch.tensor([[-100., 0., -100.], [0., -100., 0.]]))
        scores = torch.tensor([2.], requires_grad=True)
        calls = []

        def verify(ids, mask):
            calls.append(ids.clone())
            return scores

        batch = self.run_step(verify, gamma=.5, lam=1., beta=.1, epochs=2)
        self.assertEqual(len(calls), 1)
        self.assertEqual(batch["mask"].tolist(), [[True, True, False]])
        penalty = .1 * math.log(2)
        torch.testing.assert_close(batch["rewards"], torch.tensor([[-penalty, 2-penalty, 0.]]))
        targets = torch.tensor([[1-1.5*penalty, 2-penalty, 0.]])
        torch.testing.assert_close(batch["targets"], targets)
        torch.testing.assert_close(batch["advantages"], torch.tensor([[-1., 1., 0.]]))
        torch.testing.assert_close(self.critic.weight, targets * (1 - .975**2))
        self.assertTrue(all(not v.requires_grad for v in batch.values()))
        self.assertIsNone(scores.grad)
        self.assertIsNone(self.ref.weight.grad)
        self.assertEqual(self.ref.weight.count_nonzero(), 0)

    def test_ratio_uses_snapshot_not_fresh_policy(self):
        # Single-step episodes, independent features and opposite rewards.
        self.states = torch.eye(3)[:2, None, :]
        batch = self.run_step(lambda ids, mask: torch.tensor([1., -1.]),
                              epochs=2, value_coef=0., entropy_coef=0.)
        old = torch.full((2, 1), -math.log(2))
        torch.testing.assert_close(batch["old_log_probs"], old)
        # First SGD step shifts chosen-vs-other logit by +/-0.05.
        second = 1 - 2 / (1 + math.exp(-.05))
        torch.testing.assert_close(batch["losses"], torch.tensor([0., second]))
        self.assertGreater(self.actor.weight.abs().sum().item(), .19)

    def test_entropy_only_and_singleton_whitening(self):
        self.states = self.states[:, :1]
        with torch.no_grad():
            self.actor.weight[0, 0] = math.log(3)
        batch = self.run_step(lambda ids, mask: torch.ones(1), epochs=1, beta=0.,
                              value_coef=0., entropy_coef=1.)
        self.assertEqual(batch["advantages"].item(), 0.)
        self.assertAlmostEqual(batch["losses"].item(), .75*math.log(.75)+.25*math.log(.25), places=6)
        self.assertLess(self.actor.weight[0, 0].item(), math.log(3))
