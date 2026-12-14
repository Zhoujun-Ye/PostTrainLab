"""26. Standalone opd update. Do not import other exercises."""

import math

import torch
import torch.nn.functional as F


def opd_step(student, teacher, optimizer, prompt_ids, generator, *, max_new_tokens, temperature=1.):
    """Sample on-policy prefixes and make one local reverse-KL update.

    Raise ValueError if max_new_tokens < 1.
    From unpadded prompt_ids [B,P], draw T=max_new_tokens student
    tokens using torch.multinomial(probs, 1, generator=generator) for
    every row at every step. Keep EOS 0; mask later draws. Both causal
    models return [B,L,V]. On these fixed student prefixes minimize
    full-vocabulary KL(student || frozen teacher), mean over valid tokens.
    Clear gradients before backward. Return detached (ids, mask, loss)
    with response shape [B,T] and scalar pre-step loss.

    Sample autoregressively without gradients. Then teacher-force
    the fixed prompt + sampled response in one differentiable batched
    forward. Position P-1+t predicts response token t. Preserve the full
    prefix; do not resample or backpropagate through generation.
    Score the same prefixes with the teacher under no_grad.

    Models may emit fp16/bf16. Compute probabilities, scores and losses
    in float32. Assume deterministic forwards (dropout disabled).
    Raise ValueError for nonfinite or nonpositive temperature.
    Divide policy logits by temperature for sampling and replay (student only).
    """
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Expected positive finite temperature")
    if max_new_tokens < 1:
        raise ValueError("Expected a positive horizon")
    start = prompt_ids.size(1)
    seq = prompt_ids
    with torch.no_grad():
        for _ in range(max_new_tokens):
            probs = (student(seq)[:, -1].float() / temperature).softmax(-1)
            token = torch.multinomial(probs, 1, generator=generator)
            seq = torch.cat((seq, token), dim=1)
        ids = seq[:, start:]
        mask = F.pad(ids[:, :-1].eq(0).cumsum(1), (1, 0)).eq(0)
        target = teacher(seq[:, :-1])[:, start-1:][mask].float().log_softmax(-1)
    optimizer.zero_grad(set_to_none=True)
    logp = (student(seq[:, :-1])[:, start-1:][mask].float() / temperature).log_softmax(-1)
    loss = (logp.exp() * (logp - target)).sum(-1).mean()
    loss.backward()
    optimizer.step()
    return ids, mask, loss.detach()
