"""23. Standalone GSPO update. Do not import other exercises."""

import torch
import torch.nn.functional as F


def gspo_step(actor, optimizer, prompt_ids, verify, generator, *,
              group_size, max_new_tokens, temperature=1., epochs=2, clip_eps=(3e-4, 4e-4)):
    """Collect a rollout batch and perform one optimizer step per epoch.

    Repeat each row of unpadded prompt_ids [B,P] G=group_size times (G>=2).
    Deterministic causal models map ids to logits [B*G,L,V]. Draw T
    (max_new_tokens) times using torch.multinomial(probs, 1, generator=generator)
    in prompt-major order, including rows already finished. Include EOS 0
    but mask subsequent draws. Call verify(ids, mask) once on [B,G,T]
    responses for detached float scores [B,G]. Freeze rollout statistics.
    Standardize scores per prompt (population std + 1e-6).
    For each epoch use frozen responses and one ratio per sequence:
    exponentiate mean valid log-ratio. Use the paper's (low, high) clip
    tolerances or a scalar for symmetric clipping. Minimize negative
    mean sequence gain.
    Broadcast each response advantage over its valid tokens.

    Clear gradients before each backward. Return a dict of detached tensors:
    ids (responses only), mask (bool), old_log_probs and advantages
    have shape [B,G,T]; zero masked entries except in ids.
    losses contains the pre-step loss for each epoch, shape [epochs].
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
    raise NotImplementedError("TODO 23: implement the entire update")
