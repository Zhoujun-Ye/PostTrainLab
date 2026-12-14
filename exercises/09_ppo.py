"""9. Write the PPO-Clip actor and clipped critic losses."""
import torch
from torch import Tensor


def ppo_policy_loss(new_log_probs: Tensor, old_log_probs: Tensor, advantages: Tensor, clip_eps: float) -> Tensor:
    """Return a scalar loss averaged over N valid items; tensor inputs are [N].

    Use the standard pessimistic clipped surrogate with a symmetric ratio
    band around one. Treat old_log_probs and advantages as fixed, even if
    supplied with requires_grad=True. Consider both signs of advantage.
    """
    raise NotImplementedError("TODO 9: ppo_policy_loss")

def ppo_value_loss(values: Tensor, old_values: Tensor, targets: Tensor, mask: Tensor, clip_eps: float) -> Tensor:
    """Return the clipped value loss with the conventional factor 1/2.

    Tensor inputs are [B,T]; clip_eps is a scalar. The bool mask
    contains at least one valid token.
    Compare the squared errors from the raw prediction and the prediction
    clipped around old_values. Use the larger error at each valid token
    and average over valid tokens. Only values receives gradients.
    """
    raise NotImplementedError("TODO 9: ppo_value_loss")


def masked_entropy(logits: Tensor, mask: Tensor) -> Tensor:
    """Mean differentiable Shannon entropy in nats over valid [B,T] positions.

    Use the whole vocabulary of logits [B,T,V], not just the sampled token.
    At least one position is valid. Ignore padding before softmax.
    A forbidden token (logit -inf) has zero entropy contribution.
    """
    raise NotImplementedError("TODO 9: masked_entropy")


def clip_fractions(new: Tensor, old: Tensor, advantages: Tensor,
                   clip_eps: float) -> tuple[Tensor, Tensor]:
    """Return detached (outside_band, flattened_by_clip) fractions on [N].

    All N > 0 log-prob pairs count in both denominators. Use strict
    inequalities; a zero advantage is not flattened by clipping.
    """
    raise NotImplementedError("TODO 9: clip_fractions")

