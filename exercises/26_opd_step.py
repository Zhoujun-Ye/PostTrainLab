"""26. Standalone opd update. Do not import other exercises."""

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
    raise NotImplementedError("TODO 26: implement the entire update")
