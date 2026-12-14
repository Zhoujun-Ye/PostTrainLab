import unittest

from _rollout_checks import RolloutChecks
from _target import load

step = load("22_dr_grpo_step").dr_grpo_step


class UpdateTests(RolloutChecks, unittest.TestCase):
    algorithm = "dr_grpo"
    update = staticmethod(step)
