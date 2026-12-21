"""21. Standalone DAPO update. Do not import other exercises."""

import torch
import torch.nn.functional as F


def dapo_step(actor, optimizer, prompt_ids, verify, generator, *,
              group_size, max_new_tokens, temperature=1., epochs=2, eps_low=.2, eps_high=.28,
              reserve=(), length_window=0):
    """Collect a rollout batch and perform one optimizer step per epoch.

    Repeat each row of unpadded prompt_ids [B,P] G=group_size times (G>=2).
    Deterministic causal models map ids to logits [B*G,L,V]. Draw T
    (max_new_tokens) times using torch.multinomial(probs, 1, generator=generator)
    in prompt-major order, including rows already finished. Include EOS 0
    but mask subsequent draws. Call verify(ids, mask) once on [B,G,T]
    responses. Accept a dict with binary acc and raw score tensors [B,G]
    (paper: +1 for correct, -1 otherwise), or a single raw score tensor
    used for both filtering and reward. Freeze rollout statistics.
    Filter initial and reserve groups on acc alone: keep only nonconstant
    groups (mixed pass/fail). For a single tensor use raw score variation.
    For length_window W in [1,T], add clamp((T-W-valid_length)/W, -1, 0)
    before per-prompt standardization (population std + 1e-6), never
    for filtering. Zero disables the penalty; reject other W with ValueError.
    A retained group with tied shaped scores still counts.
    For each epoch use frozen responses and asymmetric PPO token
    clipping [1-eps_low,1+eps_high]. Average over valid tokens of
    retained groups only.

    Fill rejected slots in order from a finite reserve of (prompts,
    verifier) batches with the same P. Each verifier scores its own
    batch once, using that batch size in place of B. Draw batches only
    until B groups survive or the reserve runs out. Keep original
    rejected rows with zero advantages for any unfilled slots. Return
    the resulting prompts [B,P] under prompt_ids. Skip all optimizer steps
    if none survive. Never regenerate between training epochs.
    Broadcast each response advantage over its valid tokens.

    Clear gradients before each backward. Return a dict of detached tensors:
    ids (responses only), mask (bool), old_log_probs and advantages
    have shape [B,G,T]; zero masked entries except in ids.
    losses contains the pre-step loss for each epoch, shape [epochs]
    or [0] if no group survives.
    Raise ValueError if group_size < 2 or max_new_tokens < 1 or epochs < 1.

    Sample autoregressively without gradients. In each epoch, teacher-force
    the fixed prompt + sampled response in one differentiable batched
    forward. Position P-1+t predicts response token t. Preserve the full
    prefix; do not resample or backpropagate through generation.
    Keep old log-probs fixed at generation time, before any updates.
    Reject nonfinite verifier fields or nonbinary dict acc with ValueError.

    Models may emit fp16/bf16. Compute probabilities, scores and losses
    in float32. Assume deterministic forwards (dropout disabled).
    Raise ValueError for nonfinite or nonpositive temperature.
    Divide policy logits by temperature for sampling and replay.
    """
    raise NotImplementedError("TODO 21: implement the entire update")
