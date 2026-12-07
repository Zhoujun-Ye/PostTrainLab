"""6. Write the PPO-Clip actor and clipped critic losses."""

from torch import Tensor


def ppo_policy_loss(new_log_probs: Tensor, old_log_probs: Tensor, advantages: Tensor, clip_eps: float) -> Tensor:
    """Return a scalar loss averaged over N valid items; inputs are [N].

    Use the standard pessimistic clipped surrogate with a symmetric ratio
    band around one. Treat old_log_probs and advantages as fixed, even if
    supplied with requires_grad=True. Consider both signs of advantage.
    """
    raise NotImplementedError("TODO 5a: PPO-Clip policy loss")


def ppo_value_loss(values: Tensor, old_values: Tensor, targets: Tensor, mask: Tensor, clip_eps: float) -> Tensor:
    """Return the clipped value loss with the conventional factor 1/2.

    Every input is [B, T]; mask is bool with at least one valid token.
    Compare the squared errors from the raw prediction and the prediction
    clipped around old_values. Use the larger error at each valid token
    and average over valid tokens. Only values receives gradients.
    """
    raise NotImplementedError("TODO 5b: PPO clipped value loss")
