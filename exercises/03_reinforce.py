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
    with torch.no_grad():
        r = rewards.detach() # [N]
        s = scores.detach() # [N,D]
        # Compute the optimal baseline b* = (sum_i R_i * S_i) / (sum_i S_i^2)
        weights = s.square().sum(dim=-1) # [N]
        denom = weights.sum() # scalar
        if denom == 0:
            return torch.tensor(0.0, device=rewards.device)
        return (r * weights).sum() / denom # scalar


def centered_gradients(rewards: Tensor, scores: Tensor) -> tuple[Tensor, Tensor]:
    """Return detached mean ascent vectors [D] with inclusive and LOO means.

    Raise ValueError for N < 2. Use i.i.d. observations from one prompt.
    Compare
    the two estimates to expose the bias from including one's own reward.
    """
    with torch.no_grad():
        r = rewards.detach() # [N]
        s = scores.detach() # [N,D]
        n = r.shape[0]
        if n < 2:
            raise ValueError(f"Expected N >= 2 observations, got {n}")
        total = r.sum()
        b_inc = total / n # scalar
        b_loo = (total - r) / (n - 1) # [N]

        adv_inc = r - b_inc # [N]
        adv_loo = r - b_loo # [N]
        grad_inc = (adv_inc.unsqueeze(-1) * s).mean(dim=0) # [D]
        grad_loo = (adv_loo.unsqueeze(-1) * s).mean(dim=0) # [D]
        return grad_inc, grad_loo
