import torch

from ._objectives import clipped_gain


def ppo_policy_loss(new_log_probs, old_log_probs, advantages, clip_eps):
    gain = clipped_gain(new_log_probs - old_log_probs.detach(), advantages.detach(), clip_eps, clip_eps)
    return -gain.mean()


def ppo_value_loss(values, old_values, targets, mask, clip_eps):
    values, old, target = values[mask], old_values.detach()[mask], targets.detach()[mask]
    clipped = old + (values - old).clamp(-clip_eps, clip_eps)
    return 0.5 * torch.maximum((values - target).square(), (clipped - target).square()).mean()
