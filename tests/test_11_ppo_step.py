import math
import unittest

import torch

from _causal import TinyLM, check_generation, check_replay

from _target import load

topic = load("11_ppo_step")


class TrainingStepTests(unittest.TestCase):
    def setUp(self):
        self.actor = torch.nn.Embedding(4, 2)
        self.critic = torch.nn.Embedding(4, 1)
        self.ref = torch.nn.Embedding(4, 2)
        with torch.no_grad():
            for model in (self.actor, self.critic, self.ref):
                model.weight.zero_()
        self.prompts = torch.tensor([[3, 2]])
        self.opt = torch.optim.SGD([self.actor.weight, self.critic.weight], lr=.1)

    def run_step(self, verify, **kwargs):
        return topic.ppo_step(self.actor, self.critic, self.ref, self.opt, self.prompts,
                              verify, torch.Generator().manual_seed(7),
                              max_new_tokens=kwargs.pop("max_new_tokens", 1), **kwargs)

    def test_one_rollout_two_updates_and_frozen_reference(self):
        # Make a nonterminal first action and an EOS at the second step certain.
        with torch.no_grad():
            self.actor.weight.copy_(torch.tensor([[0., 0.], [0., -100.], [-100., 0.], [0., 0.]]))
        scores = torch.tensor([2.], requires_grad=True)
        calls = []

        def verify(ids, mask):
            calls.append(ids.clone())
            return scores

        batch = self.run_step(verify, max_new_tokens=3, gamma=.5, lam=1., beta=.1, epochs=2)
        self.assertEqual(len(calls), 1)
        self.assertEqual(batch["mask"].tolist(), [[True, True, False]])
        penalty = .1 * math.log(2)
        torch.testing.assert_close(batch["rewards"], torch.tensor([[-penalty, 2-penalty, 0.]]))
        targets = torch.tensor([[1-1.5*penalty, 2-penalty, 0.]])
        torch.testing.assert_close(batch["targets"], targets)
        torch.testing.assert_close(batch["advantages"], torch.tensor([[-1., 1., 0.]]))
        torch.testing.assert_close(self.critic.weight[[2, 1], 0], targets[0, :2] * (1 - .975**2))
        self.assertTrue(all(not v.requires_grad for v in batch.values()))
        self.assertIsNone(scores.grad)
        self.assertIsNone(self.ref.weight.grad)
        self.assertEqual(self.ref.weight.count_nonzero(), 0)

    def test_ratio_uses_snapshot_not_fresh_policy(self):
        # Single-step episodes, independent features and opposite rewards.
        self.prompts = torch.tensor([[2], [3]])
        batch = self.run_step(lambda ids, mask: torch.tensor([1., -1.]),
                              epochs=2, value_coef=0., entropy_coef=0.)
        old = torch.full((2, 1), -math.log(2))
        torch.testing.assert_close(batch["old_log_probs"], old)
        # First SGD step shifts chosen-vs-other logit by +/-0.05.
        second = 1 - 2 / (1 + math.exp(-.05))
        torch.testing.assert_close(batch["losses"], torch.tensor([0., second]))
        self.assertGreater(self.actor.weight.abs().sum().item(), .19)

    def test_entropy_only_and_singleton_whitening(self):
        self.prompts = torch.tensor([[0]])
        with torch.no_grad():
            self.actor.weight[0, 0] = math.log(3)
        batch = self.run_step(lambda ids, mask: torch.ones(1), epochs=1, beta=0.,
                              value_coef=0., entropy_coef=1.)
        self.assertEqual(batch["advantages"].item(), 0.)
        self.assertAlmostEqual(batch["losses"].item(), .75*math.log(.75)+.25*math.log(.25), places=6)
        self.assertLess(self.actor.weight[0, 0].item(), math.log(3))

    def test_mixed_lengths_nonzero_values_and_lambda(self):
        self.prompts = torch.tensor([[3, 1], [1, 2]])
        with torch.no_grad():
            self.actor.weight[1, 0] = 100
            self.actor.weight[2, 1] = 100
            self.critic.weight[:, 0] = torch.tensor([9., 1., 2., 8.])
        batch = self.run_step(lambda *_: torch.tensor([3., 4.]), max_new_tokens=2,
                              beta=0., gamma=.5, lam=.25, epochs=1)
        self.assertEqual(batch["mask"].tolist(), [[True, False], [True, True]])
        self.assertEqual(batch["ids"][1].tolist(), [1, 0])
        torch.testing.assert_close(batch["targets"], torch.tensor([[3., 0.], [.875, 4.]]))
        self.assertEqual(batch["old_log_probs"][0, 1].item(), 0.)
        self.assertEqual(batch["advantages"][0, 1].item(), 0.)

    def test_invalid_counts(self):
        for options in (dict(epochs=0), dict(max_new_tokens=0)):
            with self.assertRaises(ValueError):
                self.run_step(lambda *_: torch.ones(1), **options)

    def test_second_update_clips_both_actor_and_critic(self):
        self.prompts = torch.tensor([[2], [3]])
        self.opt.param_groups[0]["lr"] = 2.
        batch = self.run_step(lambda *_: torch.tensor([1., -1.]), epochs=2,
                              entropy_coef=0., clip_eps=.2)
        # First step moves both values by .5. At epoch two the pessimistic
        # clipped branches are flat for both signs of the advantage.
        torch.testing.assert_close(batch["losses"], torch.tensor([.25, -.2 + .25 * .8**2]))
        torch.testing.assert_close(self.critic.weight[2:, 0], torch.tensor([.5, -.5]))
        torch.testing.assert_close(self.actor.weight[2:].abs(), torch.full((2, 2), .5))

    def test_teacher_forced_actor_critic_and_reference(self):
        self.actor, self.critic, self.ref = TinyLM(), TinyLM(1), TinyLM(seed=17)
        self.prompts = torch.tensor([[1, 2], [2, 2]])
        params = list(self.actor.parameters()) + list(self.critic.parameters())
        self.opt = torch.optim.AdamW(params, lr=.01)
        batch = self.run_step(lambda *_: torch.tensor([1., -1.]), max_new_tokens=4)
        seq = check_generation(self, self.actor, self.prompts, batch["ids"], 2,
                               batch["old_log_probs"], batch["mask"])
        check_replay(self, self.ref, seq, 1, frozen=True)
        check_replay(self, self.critic, seq, 2)

    def test_bootstrap_only_unfinished_rows(self):
        self.prompts = torch.tensor([[1], [2]])
        with torch.no_grad():
            self.actor.weight[1, 0] = 100
            self.actor.weight[2, 1] = 100
            self.critic.weight[:, 0] = torch.tensor([9., 4., 8., 0.])
        result = self.run_step(lambda *_: torch.tensor([3., float("nan")]), beta=0.,
                               bootstrap_truncated=True, gamma=.5, epochs=1)
        torch.testing.assert_close(result["targets"], torch.tensor([[3.], [2.]]))
        torch.testing.assert_close(result["rewards"], torch.tensor([[3.], [0.]]))

    def test_bfloat16_kl_with_temperature(self):
        self.actor.bfloat16()
        self.ref.bfloat16()
        self.critic.bfloat16()
        with torch.no_grad():
            self.actor.weight[2, 1] = 1.
            self.ref.weight[2, 0] = 1.
        result = self.run_step(lambda *_: torch.ones(1), temperature=.5, beta=.2, epochs=1)
        chosen = result["ids"].item()
        old = torch.tensor([0., 2.]).log_softmax(0)[chosen]
        ref = torch.tensor([2., 0.]).log_softmax(0)[chosen]
        torch.testing.assert_close(result["old_log_probs"].squeeze(), old)
        torch.testing.assert_close(result["rewards"].squeeze(), 1 - .2 * (old - ref))
        self.assertTrue(torch.isfinite(result["losses"]).all())

    def test_reject_nonfinite_terminal_score(self):
        with self.assertRaises(ValueError):
            self.run_step(lambda *_: torch.tensor([float("inf")]))
        self.assertFalse(self.actor.weight.count_nonzero())
