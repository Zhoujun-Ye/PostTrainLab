"""16. Standalone GRPO update. Do not import other exercises."""

import torch
import torch.nn.functional as F
import math


def grpo_step(actor, optimizer, prompt_ids, verify, generator, *,
              group_size, max_new_tokens, temperature=1., epochs=2, clip_eps=.2,
              reference=None, beta=0.):
    """Collect a rollout batch and perform one optimizer step per epoch.

    Repeat each row of unpadded prompt_ids [B,P] G=group_size times (G>=2).
    Deterministic causal models map ids to logits [B*G,L,V]. Draw T
    (max_new_tokens) times using torch.multinomial(probs, 1, generator=generator)
    in prompt-major order, including rows already finished. Include EOS 0
    but mask subsequent draws. Call verify(ids, mask) once on [B,G,T]
    responses for detached float scores [B,G]. Freeze rollout statistics.
    Standardize scores per prompt (population std + 1e-6).
    For each epoch use frozen responses and token PPO clipping.
    Average within response then across responses. Optional KL:
    for beta>0 require a frozen reference. Add beta times sampled k3
    per token before reduction, using ref minus CURRENT log-prob as
    the log-ratio (same temperature). Keep gradients through current.
    With beta=0 skip the reference entirely. Raise ValueError for
    negative beta or for beta>0 without a reference.
    Broadcast each response advantage over its valid tokens.

    Clear gradients before each backward. Return a dict of detached tensors:
    ids (responses only), mask (bool), old_log_probs and advantages
    have shape [B,G,T]; zero masked entries except in ids.
    Return only the final pre-update loss as a detached scalar under
    "loss", not the full [epochs] vector of per-epoch losses.
    Raise ValueError if group_size < 2 or max_new_tokens < 1 or epochs < 1.

    Sample autoregressively without gradients. In each epoch, teacher-force
    the fixed prompt + sampled response in one differentiable batched
    forward. Position P-1+t predicts response token t. Preserve the full
    prefix; do not resample or backpropagate through generation.
    Keep old log-probs fixed at generation time, before any updates.
    Reject nonfinite used verifier scores with ValueError before updating.

    Models may emit fp16/bf16. Compute probabilities, scores and losses
    in float32. Assume deterministic forwards (dropout disabled).
    Raise ValueError for nonfinite or nonpositive temperature.
    Divide policy logits by temperature for sampling and replay.
    """
    raise NotImplementedError("TODO 16: grpo_step")
