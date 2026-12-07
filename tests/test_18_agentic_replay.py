import unittest

import torch

from _target import load

topic = load("18_agentic_replay")


class ReplayTests(unittest.TestCase):
    def test_verified_recovery_keeps_actions_on_both_sides_of_an_observation(self):
        logs = torch.tensor([[-1., -999., -3.], [-8., -9., -10.], [-4., -9., -9.]], requires_grad=True)
        mask = torch.tensor([[True, False, True], [True, True, True], [True, False, False]])
        loss = topic.rft_loss(logs, mask, torch.tensor([True, False, True]))
        torch.testing.assert_close(loss, torch.tensor(3.))
        loss.backward()
        torch.testing.assert_close(logs.grad, torch.tensor([[-.25, 0., -.25], [0., 0., 0.], [-.5, 0., 0.]]))

    def test_replay_adds_to_online_loss_without_changing_online_gradient(self):
        online = torch.tensor(.75, requires_grad=True)
        replay = torch.tensor([[-3.]], requires_grad=True)
        loss = topic.hybrid_replay_loss(online, replay, torch.tensor([[True]]), torch.tensor([True]), weight=.5)
        torch.testing.assert_close(loss, torch.tensor(2.25))
        loss.backward()
        torch.testing.assert_close(online.grad, torch.tensor(1.))
        torch.testing.assert_close(replay.grad, torch.tensor([[-.5]]))
