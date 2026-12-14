import unittest

import torch

from _target import load

topic = load("19_group_sampling")


class SamplingTests(unittest.TestCase):
    def test_fixed_budget_and_prompt_reweighting(self):
        p = torch.tensor([.5, .25, 0.])
        weights = torch.tensor([.25, .5, .25])
        mixed, count, retained = topic.sampling_stats(p, weights, 2, 21)
        torch.testing.assert_close(mixed, torch.tensor([.5, .375, 0.]))
        self.assertAlmostEqual(count.item(), 3.125)
        torch.testing.assert_close(retained, torch.tensor([.4, .6, 0.]))
        for size, expected in [(2, 32.), (4, 28.), (8, 15.875)]:
            _, count, _ = topic.sampling_stats(p[:1], torch.ones(1), size, 128)
            self.assertAlmostEqual(count.item(), expected, places=5)

    def test_no_acceptance_and_impossible_retry(self):
        for p, g in [(torch.tensor([0., 1.]), 4), (torch.tensor([.1, .9]), 1)]:
            w = torch.tensor([.5, .5])
            mixed, count, kept = topic.sampling_stats(p, w, g, 64)
            self.assertEqual(count.item(), 0.)
            self.assertEqual(kept.count_nonzero().item(), 0)
            with self.assertRaises(ValueError):
                topic.filter_gradients(mixed, w, torch.eye(2))

    def test_global_resampling_rescales_but_prompt_retry_can_rotate(self):
        updates = torch.eye(2)
        raw, fresh, retry = topic.filter_gradients(torch.tensor([.5, .125]),
                                                   torch.tensor([.5, .5]), updates)
        torch.testing.assert_close(raw, torch.tensor([.25, .0625]))
        torch.testing.assert_close(fresh, torch.tensor([.8, .2]))
        torch.testing.assert_close(retry, torch.tensor([.5, .5]))

    def test_invalid_budget_or_group(self):
        for size, budget in ((0, 1), (1, -1)):
            with self.assertRaises(ValueError):
                topic.sampling_stats(torch.tensor([.5]), torch.ones(1), size, budget)
