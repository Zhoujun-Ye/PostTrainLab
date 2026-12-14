import math

import torch


def _clipped_gain(log_ratio, advantages, eps_low, eps_high):
    ratio = log_ratio.exp()
    clipped = ratio.clamp(1 - eps_low, 1 + eps_high)
    return torch.minimum(ratio * advantages, clipped * advantages)


def log_ratio_parts(new, old, rollout, mask):
    lag = (new - old.detach()).masked_fill(~mask, 0)
    engine = (old.detach() - rollout.detach()).masked_fill(~mask, 0)
    return lag, engine


def corrected_ppo_loss(new, old, rollout, mask, advantages, clip_eps, cap):
    if not mask.any():
        return new[mask].sum()
    lag, engine = log_ratio_parts(new, old, rollout, mask)
    weights = engine.clamp(max=math.log(cap)).exp()
    gain = _clipped_gain(lag[mask], advantages.detach()[mask], clip_eps, clip_eps)
    return -(weights[mask] * gain).mean()
