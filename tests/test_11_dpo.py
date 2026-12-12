import math
import unittest

import torch

from _target import load

dpo_loss = load("11_dpo").dpo_loss


class DPOTests(unittest.TestCase):
    def test_identical_preference_margins_and_frozen_reference(self):
        chosen = torch.tensor([-2.], requires_grad=True)
        rejected = torch.tensor([-3.], requires_grad=True)
        ref_chosen = torch.tensor([-4.], requires_grad=True)
        ref_rejected = torch.tensor([-5.], requires_grad=True)
        loss = dpo_loss(chosen, rejected, ref_chosen, ref_rejected, beta=.5)
        torch.testing.assert_close(loss, torch.tensor(math.log(2)))
        loss.backward()
        torch.testing.assert_close(chosen.grad, torch.tensor([-.25]))
        torch.testing.assert_close(rejected.grad, torch.tensor([.25]))
        self.assertIsNone(ref_chosen.grad)
        self.assertIsNone(ref_rejected.grad)

    def test_large_margins_do_not_overflow(self):
        reference = torch.tensor([-1., -1.])
        loss = dpo_loss(torch.tensor([-1001., -1.]), torch.tensor([-1., -1001.]),
                        reference, reference, beta=1.)
        torch.testing.assert_close(loss, torch.tensor(500.))
