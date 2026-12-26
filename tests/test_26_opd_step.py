import unittest

import torch

from _causal import TinyLM, check_generation, check_replay

from _target import load

step = load("26_opd_step").opd_step


class DistillTests(unittest.TestCase):
    def test_reverse_kl_gradient_and_prefix(self):
        student = torch.nn.Embedding(2, 2)
        teacher = torch.nn.Embedding(2, 2)
        student.weight.data.zero_()
        teacher.weight.data.copy_(torch.tensor([[0., 0.], [0., 2.]]))
        opt = torch.optim.SGD(student.parameters(), lr=1.)
        ids, mask, loss = step(student, teacher, opt, torch.tensor([[0, 1]]),
                               torch.Generator().manual_seed(7), max_new_tokens=3)
        self.assertEqual(ids.shape, (1, 3))
        self.assertEqual(mask.tolist(), [[True, ids[0, 0] != 0, bool(ids[0, :2].all())]])
        actions = ids[mask].float()
        gaps = torch.tensor(1.).cosh().log() + 1 - 2 * actions
        torch.testing.assert_close(loss, gaps.mean())
        grad = (gaps * (.5 - actions)).mean()
        torch.testing.assert_close(student.weight, torch.tensor([[0., 0.], [-grad, grad]]))
        self.assertFalse(loss.requires_grad)
        self.assertIsNone(teacher.weight.grad)

    def test_teacher_scores_student_prefixes(self):
        student, teacher = TinyLM(), TinyLM(seed=17)
        opt = torch.optim.AdamW(student.parameters(), lr=.01)
        prompts = torch.tensor([[1, 2], [2, 2]])
        ids, mask, loss = step(student, teacher, opt, prompts,
                               torch.Generator().manual_seed(7), max_new_tokens=4, temperature=.7)
        seq = check_generation(self, student, prompts, ids, 1, temperature=.7)
        check_replay(self, teacher, seq, 1, frozen=True)
        targets = teacher.calls[0][2][:, 1:5][mask].log_softmax(-1)
        policy = (student.calls[-1][2][:, 1:5][mask] / .7).log_softmax(-1)
        torch.testing.assert_close(loss, (policy - targets).gather(1, ids[mask][:, None]).mean())

    def test_invalid_sampling_options(self):
        model = TinyLM()
        for horizon, temp in ((0, 1.), (2, float("nan"))):
            with self.assertRaises(ValueError):
                step(model, TinyLM(), torch.optim.SGD(model.parameters(), lr=.1),
                     torch.tensor([[1]]), torch.Generator(), max_new_tokens=horizon, temperature=temp)
