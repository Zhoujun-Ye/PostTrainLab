import unittest

import torch

from _rollout_checks import RolloutChecks
from _target import load

step = load("16_grpo_step").grpo_step


class UpdateTests(RolloutChecks, unittest.TestCase):
    algorithm = "grpo"
    update = staticmethod(step)

    def test_kl_gradient_uses_current_policy_not_snapshot(self):
        self.scores = torch.ones_like(self.scores)
        with torch.no_grad():
            self.ref.weight[:, 1] = 1.
        result = self.run_batch(reference=self.ref, beta=.3, epochs=1)
        ids, valid = result["ids"], result["mask"]
        states = torch.cat((self.prompts[:, -1:, None].expand(-1, 3, 1), ids[..., :-1]), 2)
        weight = torch.zeros(3, 3, requires_grad=True)
        logp = weight[states].log_softmax(-1).gather(-1, ids[..., None]).squeeze(-1)
        ref = self.ref.weight.detach()[states].softmax(-1).gather(-1, ids[..., None]).squeeze(-1)
        ratio = ref / logp.exp()
        penalty = ratio - 1 - ratio.log()
        expected = .3 * ((penalty * valid).sum(-1) / valid.sum(-1)).mean()
        torch.testing.assert_close(result["losses"][0], expected.detach())
        torch.testing.assert_close(self.actor.weight, -.9 * torch.autograd.grad(expected, weight)[0])

    def test_invalid_kl_options(self):
        for beta in (-.1, .1):
            with self.assertRaises(ValueError):
                self.run_batch(beta=beta)
