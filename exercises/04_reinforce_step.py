"""4. Standalone REINFORCE update. Do not import other exercises."""

import torch
import torch.nn.functional as F


def reinforce_step(actor, optimizer, prompt_ids, verify, generator, *,
              group_size, max_new_tokens, temperature=1.):
    """Collect one rollout batch and perform exactly one optimizer step.

    Repeat each row of unpadded prompt_ids [B,P] G=group_size times (G>=1).
    Deterministic causal models map ids to logits [B*G,L,V]. Draw T
    (max_new_tokens) times using torch.multinomial(probs, 1, generator=generator)
    in prompt-major order, including rows already finished. Include EOS 0
    but mask subsequent draws. Call verify(ids, mask) once on [B,G,T]
    responses for detached float scores [B,G]. Freeze rollout statistics.
    Use the raw verifier score as the advantage, without a baseline.
    Minimize the negative mean over B*G responses of each score
    multiplied by its own sum of valid token log-probabilities.
    Broadcast each response advantage over its valid tokens.

    Clear gradients before backward. Return a dict of detached tensors:
    ids (responses only), mask (bool), old_log_probs and advantages
    have shape [B,G,T]; zero masked entries except in ids.
    losses has shape [1] and contains the loss before the step.
    Raise ValueError if group_size < 1 or max_new_tokens < 1.

    Sample autoregressively without gradients. Then teacher-force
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
    raise NotImplementedError("TODO 04: implement the entire update")
