"""5. Compute GAE advantages and critic targets on a rollout window."""
import torch
from torch import Tensor


def gae(rewards: Tensor, values: Tensor, terminated: Tensor, gamma: float, lam: float) -> tuple[Tensor, Tensor]:
    """Return (advantages, value_targets), both detached and shaped [B, T].

    rewards and terminated have shape [B, T]; values has shape [B, T+1].
    terminated is true only on a transition into a real terminal state.
    At that transition, neither the next value nor later TD errors contribute.
    A rollout window ending without termination still bootstraps with values
    at T. There is no padding or mid-window time-limit truncation in this task.
    Use generalized lambda-return targets for the critic. gamma and lam are
    in [0, 1]. Do not mix rows or normalize across the batch.
    """
    B, T = rewards.shape

    next_values = values[:, 1:].masked_fill(terminated, 0)  # [B, T]
    deltas = rewards + gamma * next_values - values[:, :-1]  # [B, T]
    next_adv = torch.zeros_like(deltas[:, 0])  # [B]
    advantages = torch.zeros_like(deltas)  # [B, T]
    for t in reversed(range(T)):
        next_adv = deltas[:, t] + gamma * lam * next_adv.masked_fill(terminated[:, t], 0) # [B]
        advantages[:, t] = next_adv

    value_targets = advantages + values[:, :-1]  # [B, T]
    return advantages.detach(), value_targets.detach()


def n_step_returns(rewards: Tensor, values: Tensor, terminated: Tensor,
                   gamma: float, n: int) -> Tensor:
    """Explicit detached [B,T] targets, same inputs as gae except n replaces lam.
    Raise ValueError for n < 1.

    Sum up to n discounted rewards starting at each t. Bootstrap from the
    next value at the horizon or window end, never across termination.
    """
    if n < 1:
        raise ValueError("n must be positive")
    B, T = rewards.shape
    targets = torch.zeros_like(rewards)

    for t in range(T):
        G = torch.zeros_like(rewards[:, t])  # [B]
        alive = torch.ones_like(rewards[:, t], dtype=torch.bool)  # [B]
        discount = 1.0

        end = min(t + n, T)
        for k in range(t, end):
            G = G + discount * rewards[:, k] * alive
            alive = alive & ~terminated[:, k]
            discount *= gamma
        G = G + discount * values[:, end] * alive

        targets[:, t] = G
    return targets.detach()
