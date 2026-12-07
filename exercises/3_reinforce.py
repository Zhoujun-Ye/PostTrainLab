"""3. Write the Monte Carlo policy-gradient loss for terminal rewards."""

from torch import Tensor


def reinforce_loss(log_probs: Tensor, response_mask: Tensor, rewards: Tensor, baseline: float = 0.0) -> Tensor:
    """Return one differentiable scalar to minimize.

    log_probs: [B, T] sampled-token log-probabilities, already token-aligned.
    response_mask: bool [B, T]; ignore other positions. Every response has
    at least one valid token. rewards: [B], one fixed terminal reward per row.
    baseline is an external scalar; do not estimate it from this batch.
    Weight each response equally in the loss, with no length normalization
    within a response. Gradients must not flow into rewards.
    """
    raise NotImplementedError("TODO 3: REINFORCE objective")
