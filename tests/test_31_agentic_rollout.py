import unittest
from unittest.mock import Mock

import torch

from _target import load
from exercises._agentic_types import Rollout, Turn

topic = load("31_agentic_rollout")


class RolloutTests(unittest.TestCase):
    def test_policy_sees_tool_observation_and_terminal_turn_is_kept(self):
        env = Mock()
        env.reset.return_value = 10
        env.step.side_effect = [(30, 0., False, False), (40, 1., True, False)]
        policy = Mock(side_effect=[20, 21])
        actual = topic.collect_rollout(env, policy, max_turns=4)
        self.assertEqual(actual, Rollout(10, (Turn(20, 30, 0.), Turn(21, 40, 1.)), True, False))
        self.assertEqual([call.args for call in policy.call_args_list], [((10,),), ((10, 20, 30),)])
        env.reset.assert_called_once_with()
        self.assertEqual([call.args for call in env.step.call_args_list], [(20,), (21,)])

    def test_environment_truncation_and_wrapper_budget(self):
        for external in (False, True):
            with self.subTest(external=external):
                env = Mock()
                env.reset.return_value = 1
                env.step.return_value = (3, .25, False, external)
                actual = topic.collect_rollout(env, lambda history: 2, max_turns=3 if external else 1)
                self.assertEqual(actual, Rollout(1, (Turn(2, 3, .25),), False, True))
                env.step.assert_called_once_with(2)

    def test_role_mask_keeps_actions_only(self):
        roles = torch.tensor([[0, 1, 2, 1, 3], [0, 2, 2, 3, 3]])
        torch.testing.assert_close(topic.action_mask(roles),
                                   torch.tensor([[False, True, False, True, False], [False] * 5]))

    def test_invalid_turn_budget_does_not_reset(self):
        env = Mock()
        with self.assertRaises(ValueError):
            topic.collect_rollout(env, Mock(), max_turns=0)
        env.reset.assert_not_called()
