"""9. Write the PPO-Clip actor and clipped critic losses."""
import torch
from torch import Tensor


def ppo_policy_loss(new_log_probs: Tensor, old_log_probs: Tensor, advantages: Tensor, clip_eps: float) -> Tensor:
    """Return a scalar loss averaged over N valid items; tensor inputs are [N].

    Use the standard pessimistic clipped surrogate with a symmetric ratio
    band around one. Treat old_log_probs and advantages as fixed, even if
    supplied with requires_grad=True. Consider both signs of advantage.
    """
    old_log_probs = old_log_probs.detach() # [N]
    advantages = advantages.detach() # [N]

    log_ratio = new_log_probs - old_log_probs
    ratio = torch.exp(log_ratio)

    unclipped = ratio * advantages
    # Clipped surrogate objective
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    clipped = clipped_ratio * advantages

    surrogate = torch.minimum(unclipped, clipped)

    return -torch.mean(surrogate)  # Return negative for gradient descent

def ppo_value_loss(values: Tensor, old_values: Tensor, targets: Tensor, mask: Tensor, clip_eps: float) -> Tensor:
    """Return the clipped value loss with the conventional factor 1/2.

    Tensor inputs are [B,T]; clip_eps is a scalar. The bool mask
    contains at least one valid token.
    Compare the squared errors from the raw prediction and the prediction
    clipped around old_values. Use the larger error at each valid token
    and average over valid tokens. Only values receives gradients.
    """
    old_values = old_values.detach() # [B, T]
    targets = targets.detach() # [B, T]

    clipped_values = old_values + torch.clamp(values - old_values, -clip_eps, clip_eps)
    loss_unclipped = (values - targets).square() # [B, T]
    loss_clipped = (clipped_values - targets).square() # [B, T]
    loss = torch.maximum(loss_unclipped, loss_clipped) # [B, T]

    loss = loss[mask] # [N]
    
    return 0.5 * loss.mean() # Return 1/2 MSE for gradient descent


def masked_entropy(logits: Tensor, mask: Tensor) -> Tensor:
    """Mean differentiable Shannon entropy in nats over valid [B,T] positions.

    Use the whole vocabulary of logits [B,T,V], not just the sampled token.
    At least one position is valid. Ignore padding before softmax.
    A forbidden token (logit -inf) has zero entropy contribution.
    """
    valid_logits = logits[mask]  # [N, V]
    log_probs = torch.nn.functional.log_softmax(valid_logits, dim=-1)  # [N, V]
    probs = torch.exp(log_probs)  # [N, V]
    safe_log_probs = log_probs.masked_fill(
            torch.isneginf(log_probs), 0.0
        )
    entropy = -torch.sum(probs * safe_log_probs, dim=-1)  # [N]
    return entropy.mean()  # Mean over valid positions


def clip_fractions(new: Tensor, old: Tensor, advantages: Tensor,
                   clip_eps: float) -> tuple[Tensor, Tensor]:
    """Return detached (outside_band, flattened_by_clip) fractions on [N].

    All N > 0 log-prob pairs count in both denominators. Use strict
    inequalities; a zero advantage is not flattened by clipping.
    """
    ratio = torch.exp(new.detach() - old.detach())  # [N]
    outside = (ratio < 1.0 - clip_eps) | (ratio > 1.0 + clip_eps)  # [N]
    outside_band = outside.float().mean()  # Scalar fraction

    flattened = (ratio > 1.0 + clip_eps) & (advantages.detach() > 0) | (ratio < 1.0 - clip_eps) & (advantages.detach() < 0)  # [N]
    flattened_by_clip = flattened.float().mean()  # Scalar fraction

    return outside_band, flattened_by_clip

