"""16. Standalone grpo update. Do not import other exercises."""

import torch
import torch.nn.functional as F


def grpo_step(actor, optimizer, prompt_ids, verify, generator, *,
              group_size, max_new_tokens, temperature=1., epochs=2, clip_eps=.2,
              reference=None, beta=0.):
    """Implement an independent rollout and update from scratch.

    Repeat each unpadded prompt [B,P] G=group_size times (G>=2).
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
    With beta=0 skip the reference entirely.
    Clear gradients before each backward. Return a dict of detached ids,
    mask, old_log_probs, advantages (all [B,G,T], zeros outside mask
    except ids), losses (1-D pre-step scalars, one per update).
    Raise ValueError for G<2 or nonpositive horizon/update count.

    Sample autoregressively without gradients. For each update, teacher-force
    the fixed prompt + sampled response in one differentiable batched
    forward. Position P-1+t predicts response token t. Preserve the full
    prefix; do not resample or backpropagate through generation.
    Keep old log-probs fixed at generation time, before any updates.
    Reject nonfinite used verifier scores with ValueError before updating.

    Models may emit fp16/bf16. Compute probabilities, scores and losses
    in float32. Assume deterministic forwards (dropout disabled).
    Require finite temperature > 0. Divide policy logits by temperature
    for sampling AND replay.
    """
    raise NotImplementedError("TODO 16: implement the entire update")
