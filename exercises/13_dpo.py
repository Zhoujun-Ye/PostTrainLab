"""13. Write the DPO loss for a batch of chosen/rejected pairs."""
import torch
from torch import Tensor


def dpo_loss(policy_chosen: Tensor, policy_rejected: Tensor, ref_chosen: Tensor, ref_rejected: Tensor,
             beta: float) -> Tensor:
    """Return the mean DPO loss, with no label smoothing.

    All four inputs are [B] sequence log-probs (sums over response tokens).
    Compare the policy's preference margin with the frozen reference margin.
    beta scales this comparison. The result must remain finite for large
    finite margins, and gradients go only to the two policy inputs.
    """
    raise NotImplementedError("TODO 13: dpo_loss")
