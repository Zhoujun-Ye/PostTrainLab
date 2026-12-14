import unittest

from _rollout_checks import RolloutChecks
from _target import load

step = load("17_rloo_step").rloo_step


class UpdateTests(RolloutChecks, unittest.TestCase):
    algorithm = "rloo"
    update = staticmethod(step)
