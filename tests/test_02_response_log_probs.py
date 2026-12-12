import math
import unittest

import torch

from _target import load

response_log_probs = load("02_response_log_probs").response_log_probs


class ResponseLogProbsTests(unittest.TestCase):
    def test_causal_alignment_mask_and_gradient(self):
        log3 = math.log(3)
        logits = torch.tensor([[[0., log3], [log3, 0.], [0., 0.], [0., log3]],
                               [[0., 0.], [0., 0.], [0., 0.], [0., 0.]]], requires_grad=True)
        ids = torch.tensor([[0, 1, 0, 1], [1, 0, 0, 0]])
        mask = torch.tensor([[False, True, True, False], [False, False, False, False]])
        actual = response_log_probs(logits, ids, mask)
        log075 = math.log(.75)
        torch.testing.assert_close(actual, torch.tensor([[0., log075, log075, 0.], [0., 0., 0., 0.]]))
        actual.sum().backward()
        torch.testing.assert_close(logits.grad[0, :2], torch.tensor([[-.25, .25], [.25, -.25]]))
        self.assertEqual(logits.grad[0, 2:].count_nonzero().item(), 0)
        self.assertEqual(logits.grad[1].count_nonzero().item(), 0)

    def test_fp16_and_bf16_keep_small_log_probs_finite(self):
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                logits = torch.tensor([[[4000., 0.], [0., 0.]]], dtype=dtype)
                actual = response_log_probs(logits, torch.tensor([[0, 1]]), torch.tensor([[False, True]]))
                torch.testing.assert_close(actual, torch.tensor([[0., -4000.]], dtype=torch.float32))
