"""30. Separate policy lag from rollout engine mismatch."""
from torch import Tensor


def log_ratio_parts(new: Tensor, old: Tensor, rollout: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
    """[B,T] selected log-probs and bool action mask -> two masked log ratios.

    Return current learner vs frozen training snapshot (differentiable)
    and frozen training snapshot vs actual behavior engine (detached).
    Invalid entries are zero. Their sum must recover the full log ratio.
    """
    raise NotImplementedError("TODO 30a: policy lag vs engine mismatch")


def corrected_ppo_loss(new: Tensor, old: Tensor, rollout: Tensor, mask: Tensor,
                       advantages: Tensor, clip_eps: float, cap: float) -> Tensor:
    """Mean negative PPO gain with a detached token TIS multiplier (29).

    Clip the policy-lag ratio only. Cap the engine correction above at cap
    before multiplying the gain. Divide by valid token count, not the sum
    of weights. Tensor inputs are [B,T]; clip_eps and cap > 0 are scalars.
    Only new gets gradients. No valid actions -> differentiable zero.
    """
    raise NotImplementedError("TODO 30b: TIS-weighted PPO")
