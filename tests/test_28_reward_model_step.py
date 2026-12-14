import unittest

import torch

from _causal import TinyLM
from _target import load

step = load("28_reward_model_step").reward_model_step


class RewardTests(unittest.TestCase):
    def test_last_response_not_padding(self):
        model = torch.nn.Embedding(4, 1)
        model.weight.data.zero_()
        opt = torch.optim.SGD(model.parameters(), lr=1.)
        ids = torch.tensor([[[3, 2, 1], [3, 2, 0]]])
        mask = torch.tensor([[[False, True, True], [False, True, False]]])
        scores, loss = step(model, opt, ids, mask)
        self.assertFalse(scores.requires_grad or loss.requires_grad)
        torch.testing.assert_close(scores, torch.zeros(1, 2))
        torch.testing.assert_close(loss, torch.tensor(2.).log())
        torch.testing.assert_close(model.weight[:, 0], torch.tensor([0., .5, -.5, 0.]))

    def test_same_final_token_different_prefixes(self):
        ids = torch.tensor([[[1, 2, 0, 0], [1, 1, 2, 0]],
                            [[2, 1, 0, 0], [2, 2, 1, 0]]])
        mask = torch.tensor([[[0, 1, 1, 0], [0, 1, 1, 1]]]).bool().expand_as(ids)
        model = TinyLM(outputs=1)
        opt = torch.optim.AdamW(model.parameters(), lr=.01)
        scores, loss = step(model, opt, ids, mask)
        oracle = TinyLM(outputs=1)
        with torch.no_grad():
            expected = torch.stack([oracle(row[None, :length])[0, -1, 0]
                                    for row, length in zip(ids.flatten(0, 1), [3, 4, 3, 4])])
        torch.testing.assert_close(scores, expected.view(2, 2))
        gap = scores[:, 0] - scores[:, 1]
        torch.testing.assert_close(loss, torch.nn.functional.softplus(-gap).mean())
