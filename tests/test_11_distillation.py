import math
import unittest

import torch

from _target import load

topic = load("11_distillation")


class DistillationTests(unittest.TestCase):
    def test_exact_reverse_kl_and_frozen_teacher(self):
        student = torch.tensor([[[math.log(3), 0.], [0., 4.]]], requires_grad=True)
        teacher = torch.zeros_like(student, requires_grad=True)
        loss = topic.opd_reverse_kl(student, teacher, torch.tensor([[True, False]]))
        torch.testing.assert_close(loss, torch.tensor(.13081204))
        loss.backward()
        torch.testing.assert_close(student.grad, torch.tensor([[[.2059898, -.2059898], [0., 0.]]]))
        self.assertIsNone(teacher.grad)

    def test_multiteacher_routing_and_action_mask(self):
        old = torch.tensor([[-2., -2.], [-2., -2.]], requires_grad=True)
        teachers = torch.tensor([[[-2., -2.], [-1., -10.]], [[-4., -1.], [-2., -2.]]], requires_grad=True)
        mask = torch.tensor([[True, False], [True, True]])
        out = topic.mopd_token_advantages(old, teachers, torch.tensor([1, 0]), mask)
        torch.testing.assert_close(out, torch.tensor([[1., 0.], [-2., 1.]]))
        self.assertFalse(out.requires_grad)

    def test_sampled_opd_gap_is_local_and_frozen(self):
        old = torch.tensor([[-1., -2., -4.]], requires_grad=True)
        teacher = torch.tensor([[-3., -6., -2.]], requires_grad=True)
        out = topic.opd_token_advantages(old, teacher, torch.tensor([[True, False, True]]))
        torch.testing.assert_close(out, torch.tensor([[-2., 0., 2.]]))
        self.assertFalse(out.requires_grad)
