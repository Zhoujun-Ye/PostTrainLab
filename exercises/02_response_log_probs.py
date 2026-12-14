"""2. Gather response token log-probabilities from causal logits."""
import torch
from torch import Tensor


def response_log_probs(logits: Tensor, input_ids: Tensor, response_mask: Tensor) -> Tensor:
    """Return a [B, T] array aligned with input_ids, not with logits.

    logits: [B, T, V]; time t predicts the token at t + 1.
    input_ids: valid vocabulary IDs, [B, T].
    response_mask: bool [B, T], true for sampled tokens (including EOS).
    The first column is false. Prompt/padding positions and rows with no
    response return exact zeros. Unscored logits may be nonfinite;
    their gradients must still be exactly zero.
    For FP16 or BF16 logits, compute and return FP32; otherwise keep dtype.
    """
    raise NotImplementedError("TODO 2: response_log_probs")
