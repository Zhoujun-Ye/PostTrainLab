"""6. Compute completion-only SFT loss from causal LM logits."""
import torch
from torch import Tensor


def masked_sft_loss(logits: Tensor, labels: Tensor, ignore_index: int = -100) -> Tensor:
    """Return mean token cross-entropy over the supervised next-token targets.

    logits is [B, T, V], labels is [B, T] with vocabulary IDs or ignore_index.
    Label at t is predicted by logits at t - 1; ignore label at index zero.
    Prompt and padding labels are already marked ignore_index. Average over
    all valid target tokens, not the batch size or the response lengths.
    If none remain, return a differentiable zero with zero logits gradient.
    For FP16/BF16 inputs, compute and return the loss in FP32.
    """
    targets = labels[:, 1:] # [B, T-1]
    mask = targets != ignore_index # [B, T-1]
    valid_logits = logits[:, :-1][mask] # [B, T-1, V]
    if not valid_logits.numel():
        return valid_logits.sum() # differentiable zero
    if valid_logits.dtype in (torch.float16, torch.bfloat16):
        valid_logits = valid_logits.float()
    return torch.nn.functional.cross_entropy(valid_logits, targets[mask])
