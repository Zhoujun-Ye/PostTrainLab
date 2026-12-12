"""3. Write the Monte Carlo policy-gradient loss for terminal rewards."""
import torch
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
    sequence_log_probs = log_probs.masked_fill(~response_mask, 0).sum(dim=-1) # [B]
    advantages = rewards.detach() - baseline # [B]
    return -(sequence_log_probs * advantages).mean() # scalar


def optimal_baseline(rewards: Tensor, scores: Tensor) -> Tensor:
    """Detached scalar minimizing the empirical second moment of (R-b)*score.

    rewards [N], scores [N,D] are samples and their grad log pi vectors.
    Return zero when all scores vanish. This is a diagnostic, not an
    independent baseline for the very samples used to fit it.
    """
    raise NotImplementedError("TODO 3b: score-weighted baseline")


def centered_gradients(rewards: Tensor, scores: Tensor) -> tuple[Tensor, Tensor]:
    """Return detached mean ascent vectors [D] with inclusive and LOO means.

    N >= 2 i.i.d. observations from one prompt, shapes as above. Compare
    the two estimates to expose the bias from including one's own reward.
    """
    raise NotImplementedError("TODO 3c: inclusive vs leave-one-out baseline")
