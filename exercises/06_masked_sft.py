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
    raise NotImplementedError("TODO 6: masked_sft_loss")
