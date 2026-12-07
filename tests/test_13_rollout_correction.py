import math
import unittest

import torch

from _target import load

weights = load("13_rollout_correction").token_tis_weights


class RolloutCorrectionTests(unittest.TestCase):
    def test_cap_and_direction(self):
        old = torch.tensor([[-1., -3. - math.log(2), -2., -1.]], requires_grad=True)
        rollout = torch.tensor([[-1001., -3., -2., -20.]], requires_grad=True)
        result = weights(old, rollout, torch.tensor([[True, True, True, False]]), cap=2.)
        torch.testing.assert_close(result, torch.tensor([[2., .5, 1., 0.]]))
        self.assertFalse(result.requires_grad)
