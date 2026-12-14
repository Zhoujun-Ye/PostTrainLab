"""Small context-sensitive causal model for training-path checks."""
import torch
from torch import nn


class TinyLM(nn.Module):
    def __init__(self, outputs=3, seed=13):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.embed = nn.Embedding(3, 6)
            self.rnn = nn.GRU(6, 8, batch_first=True)
            self.head = nn.Linear(8, outputs)
        self.calls = []

    def forward(self, ids):
        hidden, _ = self.rnn(self.embed(ids))
        logits = self.head(hidden)
        self.calls.append((torch.is_grad_enabled(), ids.detach().clone(), logits.detach()))
        return logits


def check_replay(case, model, seq, updates, *, frozen=False):
    # Both full inputs with sliced logits and pre-shifted inputs are valid.
    calls = [ids for grad, ids, _ in model.calls if grad != frozen]
    case.assertEqual(len(calls), updates)
    if frozen:
        case.assertTrue(all(not grad for grad, _, _ in model.calls))
    for ids in calls:
        case.assertIn(ids.size(1), (seq.size(1), seq.size(1) - 1))
        torch.testing.assert_close(ids, seq[:, :ids.size(1)])


def check_generation(case, model, prompts, ids, updates, old=None, mask=None, temperature=1.):
    response = ids.reshape(prompts.size(0), -1)
    seq = torch.cat((prompts, response), dim=1)
    steps = response.size(1)
    sampled = []
    for t in range(steps):
        grad, prefix, logits = model.calls[t]
        case.assertFalse(grad, "generation must not build an autograd graph")
        torch.testing.assert_close(prefix, seq[:, :prompts.size(1) + t])
        sampled.append((logits[:, -1] / temperature).log_softmax(-1).gather(1, response[:, t:t+1]))
    if old is not None:
        expected = torch.cat(sampled, dim=1).reshape_as(ids)
        torch.testing.assert_close(old, expected.masked_fill(~mask, 0))
    check_replay(case, model, seq, updates)
    return seq
