import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from posttrainlab.algorithms.reinforce.loss import reinforce_loss
from posttrainlab.algorithms.reinforce.trainer import run, train_step
from posttrainlab.core.data import RLExample, write_examples
from posttrainlab.core.rollout import RolloutBatch
from posttrainlab.environments.math.verifier import score

TRAINER = "posttrainlab.algorithms.reinforce.trainer"


class TinyPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.logits = torch.nn.Parameter(torch.zeros(2))

    def forward(self, input_ids, **kwargs):
        return SimpleNamespace(logits=self.logits.expand(*input_ids.shape, 2))


class ReinforceLossTests(unittest.TestCase):
    def test_gradient_direction_and_detached_rewards(self):
        log_probs = torch.tensor([-1.0, -2.0], requires_grad=True)
        rewards = torch.tensor([1.0, 0.0], requires_grad=True)
        reinforce_loss(log_probs, rewards, baseline=0.5).backward()
        torch.testing.assert_close(log_probs.grad, torch.tensor([-0.25, 0.25]))
        self.assertIsNone(rewards.grad)

    def test_vanilla_reinforce_does_not_train_on_zero_reward(self):
        log_probs = torch.tensor([-1.0, -2.0], requires_grad=True)
        reinforce_loss(log_probs, torch.tensor([1.0, 0.0])).backward()
        torch.testing.assert_close(log_probs.grad, torch.tensor([-0.5, 0.0]))

    def test_rejects_broadcasting(self):
        with self.assertRaises(ValueError):
            reinforce_loss(torch.ones(2), torch.ones(2, 1))


class ReinforceTrainerTests(unittest.TestCase):
    def test_ragged_micro_batches_match_one_batch_and_keep_sampling_on_policy(self):
        examples = [RLExample(str(i), str(i), 7) for i in range(3)]
        all_ids = torch.tensor([[0, 1, 0], [0, 1, 0], [0, 1, 1]])
        masks = torch.tensor([[True, False], [True, False], [True, True]])
        attention = torch.cat((torch.ones(3, 1, dtype=torch.long), masks.long()), dim=1)
        ended = torch.tensor([True, False, True])
        for micro in (2, 3):
            with self.subTest(micro=micro):
                model = TinyPolicy()
                optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
                seen = []

                def sample(policy, tokenizer, prompts, *, max_new_tokens, greedy, precision):
                    self.assertFalse(greedy)
                    self.assertFalse(policy.training)
                    torch.testing.assert_close(policy.logits.detach(), torch.zeros(2))
                    indices = [int(prompt) for prompt in prompts]
                    seen.extend(indices)
                    return RolloutBatch(all_ids[indices], 1, attention[indices], masks[indices],
                                        [r"\boxed{7}"] * len(indices), ended[indices])

                with patch(f"{TRAINER}.rollout_batch", side_effect=sample):
                    metrics = train_step(model, None, optimizer, examples, scorer=score, baseline=0.5,
                                         micro_batch_size=micro, max_new_tokens=2, precision="fp32")
                self.assertEqual(seen, [0, 1, 2])
                torch.testing.assert_close(model.logits.detach(), torch.tensor([-1 / 6, 1 / 6]))
                self.assertAlmostEqual(metrics["mean_reward"], 2 / 3)
                self.assertAlmostEqual(metrics["unfinished_rate"], 1 / 3)
                self.assertEqual(metrics["rollout_tokens"], 4)

    def test_run_records_baseline_from_prior_steps_and_saves_policy(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "data"
            write_examples(data / "train.jsonl", [RLExample("task", "one plus one", 2)])
            checkpoint = root / "weights"
            checkpoint.mkdir()
            (checkpoint / "model.safetensors").write_bytes(b"fixture")
            args = SimpleNamespace(run_id="test", data=str(data), model_dir=str(checkpoint), steps=2,
                                   batch_size=1, micro_batch_size=1, max_new_tokens=8, precision="fp32",
                                   seed=42, lr=1e-3, baseline="ema", baseline_decay=0.9)
            model = TinyPolicy()
            model.save_pretrained = Mock()
            tokenizer = Mock()
            row = RolloutBatch(torch.tensor([[0, 1]]), 1, torch.ones(1, 2), torch.ones(1, 1, dtype=torch.bool),
                               [r"\boxed{2}"], torch.tensor([True]))
            with (patch(f"{TRAINER}.load_policy", return_value=(model, tokenizer)),
                  patch(f"{TRAINER}.rollout_batch", return_value=row) as sample,
                  patch(f"{TRAINER}.print", create=True)):
                run(args, output_root=root / "outputs")
                with self.assertRaises(FileExistsError):
                    run(args, output_root=root / "outputs")

            out = root / "outputs" / "test"
            self.assertIn("On the last line", sample.call_args.args[2][0])
            self.assertNotIn("\\boxed{2}", sample.call_args.args[2][0])
            records = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
            self.assertEqual(records[0]["baseline"], 0.0)
            self.assertAlmostEqual(records[1]["baseline"], 0.1)
            self.assertGreater(model.logits[1].item(), 0.0)
            manifest = json.loads((out / "manifest.json").read_text())
            self.assertEqual(manifest["decoding"]["mode"], "sample")
            self.assertEqual(set(manifest["data_input"]), {"path", "sha256"})
            model.save_pretrained.assert_called_once_with(out / "policy")
            tokenizer.save_pretrained.assert_called_once_with(out / "policy")
