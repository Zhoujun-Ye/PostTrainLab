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
    raise NotImplementedError("TODO 5: gae")


def n_step_returns(rewards: Tensor, values: Tensor, terminated: Tensor,
                   gamma: float, n: int) -> Tensor:
    """Explicit detached [B,T] targets, same inputs as gae except n replaces lam.
    Raise ValueError for n < 1.

    Sum up to n discounted rewards starting at each t. Bootstrap from the
    next value at the horizon or window end, never across termination.
    """
    raise NotImplementedError("TODO 5: n_step_returns")
