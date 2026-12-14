import unittest

import torch

from _causal import TinyLM
from _target import load

step = load("07_sft_step").sft_step


class UpdateTests(unittest.TestCase):
    def test_shift_mask_and_exact_sgd(self):
        actor = torch.nn.Embedding(4, 4)
        actor.weight.data.zero_()
        actor.weight.grad = torch.ones_like(actor.weight)
        opt = torch.optim.SGD(actor.parameters(), lr=1.)
        ids = torch.tensor([[3, 2, 1, 0], [3, 2, 0, 3]])
        mask = torch.tensor([[False, False, True, True], [False, False, True, False]])
        expected = torch.zeros_like(actor.weight)
        loss = step(actor, opt, ids, mask)
        torch.testing.assert_close(loss, torch.tensor(4.).log())
        expected[2] = torch.tensor([.5, .5, -.5, -.5]) / 3
        expected[1] = torch.tensor([.75, -.25, -.25, -.25]) / 3
        self.assertFalse(loss.requires_grad)
        torch.testing.assert_close(actor.weight, expected)

    def test_unequal_microbatches_match_global_token_mean(self):
        ids = torch.tensor([[1, 2, 0, 0], [2, 1, 2, 0], [2, 1, 0, 0]])
        mask = torch.tensor([[0, 1, 0, 0], [0, 1, 1, 1], [0, 0, 1, 0]]).bool()
        full, split = TinyLM(), TinyLM()
        expected = step(full, torch.optim.SGD(full.parameters(), lr=.1), ids, mask)
        opt = torch.optim.SGD(split.parameters(), lr=.1)
        actual = step(split, opt, ids, mask, micro_batch_size=2)
        self.assertTrue(all(x.size(0) <= 2 for _, x, _ in split.calls))
        torch.testing.assert_close(actual, expected)
        for a, b in zip(full.parameters(), split.parameters()):
            torch.testing.assert_close(a, b)

    def test_empty_labels_skip_adamw(self):
        actor = TinyLM()
        opt = torch.optim.AdamW(actor.parameters())
        ids = torch.tensor([[1, 2]])
        loss = step(actor, opt, ids, torch.zeros_like(ids, dtype=torch.bool))
        self.assertEqual(loss.item(), 0.)
        self.assertFalse(opt.state)

    def test_invalid_microbatch_size(self):
        actor = TinyLM()
        ids = torch.tensor([[1, 2]])
        with self.assertRaises(ValueError):
            step(actor, torch.optim.SGD(actor.parameters(), lr=.1), ids, ids.bool(), micro_batch_size=0)
