import math

import torch


def _clipped_gain(log_ratio, advantages, eps_low, eps_high):
    ratio = log_ratio.exp()
    clipped = ratio.clamp(1 - eps_low, 1 + eps_high)
    return torch.minimum(ratio * advantages, clipped * advantages)


def informative_groups(passed):
    return passed.any(-1) & ~passed.all(-1)


def dapo_loss(new, old, mask, advantages, keep, eps_low, eps_high):
    active = mask & keep[:, None, None]
    new_valid = new[active]
    if not new_valid.numel():
        return new_valid.sum()
    log_ratio = new_valid - old.detach()[active]
    credit = advantages.detach()[..., None].expand_as(new)[active]
    return -_clipped_gain(log_ratio, credit, eps_low, eps_high).mean()


def dr_grpo_loss(new, old, mask, rewards, clip_eps, max_completion_length):
    rewards = rewards.detach()
    advantages = rewards - rewards.mean(-1, keepdim=True)
    log_ratio = new[mask] - old.detach()[mask]
    credit = advantages[..., None].expand_as(new)[mask]
    gain = _clipped_gain(log_ratio, credit, clip_eps, clip_eps)
    return -gain.sum() / (new.size(0) * new.size(1) * max_completion_length)


def gspo_loss(new, old, mask, advantages, clip_eps):
    token_log_ratios = (new - old.detach()).masked_fill(~mask, 0)
    sequence_log_ratio = token_log_ratios.sum(-1) / mask.sum(-1)
    low, high = clip_eps if isinstance(clip_eps, tuple) else (clip_eps, clip_eps)
    return -_clipped_gain(sequence_log_ratio, advantages.detach(), low, high).mean()


def cispo_loss(new, old, mask, advantages, max_ratio):
    new_valid = new[mask]
    log_ratio = new_valid.detach() - old.detach()[mask]
    weight = log_ratio.clamp(max=math.log(max_ratio)).exp()
    return -(weight * advantages.detach()[mask] * new_valid).mean()


def overlong_penalty(lengths, limit, window):
    if not 0 < window <= limit:
        raise ValueError("Expected 0 < window <= limit")
    return ((limit - window - lengths) / window).clamp(-1, 0)
