import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from posttrainlab.core.policy import response_log_prob


class PrecisionTests(unittest.TestCase):
    def test_precision_controls_forward_autocast(self):
        ids = torch.tensor([[0, 1]])
        model = lambda *args, **kwargs: SimpleNamespace(logits=torch.zeros(1, 2, 2))
        for precision in ("fp32", "bf16"):
            with self.subTest(precision=precision), patch("torch.autocast") as autocast:
                response_log_prob(model, ids, 1, precision=precision)
                autocast.assert_called_once_with("cuda", dtype=torch.bfloat16, enabled=precision == "bf16")

    def test_low_precision_logits_are_scored_in_fp32(self):
        logits = torch.tensor([[[0, -9], [1, -2]]], dtype=torch.bfloat16)
        ids = torch.tensor([[0, 1]])
        result = response_log_prob(lambda *a, **kw: SimpleNamespace(logits=logits), ids, 1)
        torch.testing.assert_close(result, logits[:, 0].float().log_softmax(-1)[:, 1])
