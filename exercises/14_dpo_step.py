"""14. Standalone dpo update. Do not import other exercises."""

import torch
import torch.nn.functional as F


def dpo_step(actor, reference, optimizer, ids, mask, *, beta=.1):
    """Run one optimizer update and return the detached scalar pre-step loss.

    Causal models return [batch,L,V]. ids and bool response mask are
    [B,2,L] (chosen first, rejected second). Each row starts with
    unscored prompt tokens and contains a nonempty response. Ignore padding.
    Sum shifted response log-probs per sequence. Apply mean DPO loss
    with beta scaling the policy minus frozen reference preference margin.
    Clear stale gradients before backward.

    Teacher-force the recorded sequences in a batched causal forward.
    Position i predicts token i+1; apply the mask to targets, not inputs.
    Do not generate new answers.

    Models may emit fp16/bf16. Compute probabilities, scores and losses
    in float32. Assume deterministic forwards (dropout disabled).
    """
    raise NotImplementedError("TODO 14: implement the entire update")
