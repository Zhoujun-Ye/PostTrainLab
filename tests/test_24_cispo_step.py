import unittest

from _rollout_checks import RolloutChecks
from _target import load

step = load("24_cispo_step").cispo_step


class UpdateTests(RolloutChecks, unittest.TestCase):
    algorithm = "cispo"
    update = staticmethod(step)
