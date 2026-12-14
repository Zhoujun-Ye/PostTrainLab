import math
import unittest

import torch

from _target import load

masked_sft_loss = load("06_masked_sft").masked_sft_loss


class MaskedSFTTests(unittest.TestCase):
    def test_causal_shift_and_token_mean(self):
        a = math.log(3)
        logits = torch.tensor([[[a, 0.], [0., 0.], [0., a], [0., 0.]],
                               [[a, 0.], [0., 0.], [0., 0.], [0., 0.]]], requires_grad=True)
        labels = torch.tensor([[1, 0, -100, 1], [0, 1, -100, -100]])
        loss = masked_sft_loss(logits, labels)
        torch.testing.assert_close(loss, torch.tensor(.6538862))
        loss.backward()
        torch.testing.assert_close(logits.grad, torch.tensor([
            [[-1 / 12, 1 / 12], [0., 0.], [1 / 12, -1 / 12], [0., 0.]],
            [[.25, -.25], [0., 0.], [0., 0.], [0., 0.]],
        ]))

    def test_all_ignored_is_differentiable_zero(self):
        logits = torch.zeros(1, 2, 3, requires_grad=True)
        loss = masked_sft_loss(logits, torch.tensor([[2, -100]]))
        self.assertEqual(loss.item(), 0.)
        loss.backward()
        torch.testing.assert_close(logits.grad, torch.zeros_like(logits))

    def test_low_precision_empty_and_nonempty(self):
        for dtype in (torch.bfloat16, torch.float16):
            for target in (-100, 1):
                logits = torch.zeros(1, 2, 3, dtype=dtype, requires_grad=True)
                loss = masked_sft_loss(logits, torch.tensor([[-100, target]]))
                self.assertEqual(loss.dtype, torch.float32)
                loss.backward()
                self.assertTrue(torch.isfinite(logits.grad).all())
