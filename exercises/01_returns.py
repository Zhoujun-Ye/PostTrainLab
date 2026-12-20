"""1. Discounted reward-to-go across a batched rollout window."""

import torch
from torch import Tensor

@torch.no_grad()
def discounted_returns(rewards: Tensor, terminated: Tensor, bootstrap: Tensor, gamma: float) -> Tensor:
    """Return detached [B, T] returns. rewards and bool terminated are [B, T].

    Keep the reward at a terminal transition, but do not bootstrap or look
    beyond it. Use bootstrap [B] at the end of a nonterminal window. No padding.
    """
    raise NotImplementedError("TODO 1: discounted_returns")

