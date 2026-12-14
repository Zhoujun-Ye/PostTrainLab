"""7. Standalone sft update. Do not import other exercises."""

import torch
import torch.nn.functional as F


def sft_step(actor, optimizer, ids, mask, *, micro_batch_size=None):
    """Run one optimizer update and return the detached scalar pre-step loss.

    Causal models return [batch,L,V]. ids and bool response mask are
    [B,L]. Ignore prompt and right-padding positions. Rows without
    response targets contribute neither loss nor token count.
    micro_batch_size limits rows per forward (None means full batch).
    Raise ValueError if a supplied micro_batch_size is less than 1.
    Accumulate gradients across microbatches with ONE global valid-token
    denominator and step once. If all labels are masked, return zero
    without stepping (even with weight decay).
    Minimize mean next-token cross entropy over all response tokens.
    Clear stale gradients before backward.

    Teacher-force the recorded sequences in a batched causal forward.
    Position i predicts token i+1; apply the mask to targets, not inputs.
    Do not generate new answers.

    Models may emit fp16/bf16. Compute probabilities, scores and losses
    in float32. Assume deterministic forwards (dropout disabled).
    """
    raise NotImplementedError("TODO 07: implement the entire update")
