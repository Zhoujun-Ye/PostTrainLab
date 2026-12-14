import unittest

from _rollout_checks import RolloutChecks
from _target import load

step = load("23_gspo_step").gspo_step


class UpdateTests(RolloutChecks, unittest.TestCase):
    algorithm = "gspo"
    update = staticmethod(step)
