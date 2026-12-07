"""4. Compute GAE advantages and critic targets on a rollout window."""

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
    raise NotImplementedError("TODO 4: GAE and value targets")
