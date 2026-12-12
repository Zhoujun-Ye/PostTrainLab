import torch

from ._objectives import clipped_gain


def ppo_policy_loss(new_log_probs, old_log_probs, advantages, clip_eps):
    gain = clipped_gain(new_log_probs - old_log_probs.detach(), advantages.detach(), clip_eps, clip_eps)
    return -gain.mean()


def ppo_value_loss(values, old_values, targets, mask, clip_eps):
    values, old, target = values[mask], old_values.detach()[mask], targets.detach()[mask]
    clipped = old + (values - old).clamp(-clip_eps, clip_eps)
    return 0.5 * torch.maximum((values - target).square(), (clipped - target).square()).mean()


def masked_entropy(logits, mask):
    log_p = logits[mask].log_softmax(-1)
    return -(log_p.exp() * log_p.masked_fill(log_p.isneginf(), 0)).sum(-1).mean()


@torch.no_grad()
def clip_fractions(new, old, advantages, clip_eps):
    ratio = (new - old).exp()
    low, high = ratio < 1 - clip_eps, ratio > 1 + clip_eps
    flat = (low & (advantages < 0)) | (high & (advantages > 0))
    return (low | high).to(new.dtype).mean(), flat.to(new.dtype).mean()
