import torch

from ._objectives import clipped_gain


@torch.no_grad()
def group_advantages(rewards, std_eps=1e-6):
    mean = rewards.mean(dim=1, keepdim=True)
    std = rewards.std(dim=1, correction=0, keepdim=True)
    return (rewards - mean) / (std + std_eps)


def grpo_loss(new_log_probs, old_log_probs, response_mask, advantages, clip_eps):
    log_ratio = (new_log_probs - old_log_probs.detach()).masked_fill(~response_mask, 0)
    gain = clipped_gain(log_ratio, advantages.detach().unsqueeze(-1), clip_eps, clip_eps)
    per_response = gain.masked_fill(~response_mask, 0).sum(-1) / response_mask.sum(-1)
    return -per_response.mean()
