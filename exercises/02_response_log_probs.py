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
    if logits.dtype in (torch.float16, torch.bfloat16):
            logits = logits.float()
    log_probs = logits.log_softmax(dim=-1) # [B, T, V]
    shifted_log_probs = log_probs[:, :-1] # [B, T - 1, V]
    shifted_input_ids = input_ids[:, 1:] # [B, T - 1]
    selected_log_probs = shifted_log_probs.gather(-1, shifted_input_ids.unsqueeze(-1)).squeeze(-1) # [B, T - 1]
    masked_log_probs = selected_log_probs.masked_fill(~response_mask[:, 1:], 0) # [B, T - 1]
    return torch.nn.functional.pad(masked_log_probs, (1, 0)) # [B, T]
