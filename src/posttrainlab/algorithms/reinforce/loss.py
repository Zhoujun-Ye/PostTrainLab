"""REINFORCE for one terminal reward per sampled response."""

import torch


def reinforce_loss(log_probs: torch.Tensor, rewards: torch.Tensor, baseline: float = 0.0) -> torch.Tensor:
    """Negative policy-gradient objective; log_probs are sums over response tokens."""
    if log_probs.ndim != 1 or log_probs.shape != rewards.shape or not log_probs.numel():
        raise ValueError("Expected matching nonempty [batch] log-probs and rewards.")
    advantages = (rewards - baseline).detach()
    return -(advantages * log_probs).mean()
