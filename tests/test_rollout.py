import unittest
from unittest.mock import Mock

import torch

from posttrainlab.core.rollout import _decode_responses


class ResponseDecodingTests(unittest.TestCase):
    def test_eos_is_scored_but_not_decoded(self):
        response_ids = torch.tensor([
            [2, 9, 0, 0],  # early EOS, then padding
            [3, 4, 5, 8],  # alternate EOS at the token limit
            [8, 8, 8, 8],  # empty answer, padded with EOS
            [1, 3, 4, 5],  # truncated without EOS
        ])
        tokenizer = Mock()
        tokenizer.batch_decode.return_value = ["a", "b", "", "c"]
        texts, mask, ended = _decode_responses(tokenizer, response_ids, [8, 9])

        tokenizer.batch_decode.assert_called_once_with(
            [[2], [3, 4, 5], [], [1, 3, 4, 5]], skip_special_tokens=False,
        )
        self.assertEqual(texts, ["a", "b", "", "c"])
        self.assertEqual(ended.tolist(), [True, True, True, False])
        self.assertEqual(mask.int().tolist(), [
            [1, 1, 0, 0], [1, 1, 1, 1], [1, 0, 0, 0], [1, 1, 1, 1],
        ])
