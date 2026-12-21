import torch


def _clipped_gain(log_ratio, advantages, eps_low, eps_high):
    ratio = log_ratio.exp()
    clipped = ratio.clamp(1 - eps_low, 1 + eps_high)
    return torch.minimum(ratio * advantages, clipped * advantages)


@torch.no_grad()
def group_advantages(rewards, std_eps=1e-6):
    std, mean = torch.std_mean(rewards, dim=1, correction=0, keepdim=True)
    return (rewards - mean) / (std + std_eps)


def grpo_loss(new_log_probs, old_log_probs, response_mask, advantages, clip_eps):
    return _clipped_response_loss(new_log_probs, old_log_probs, response_mask,
                                  advantages.unsqueeze(-1), clip_eps)


@torch.no_grad()
def rloo_advantages(rewards):
    group_size = rewards.size(-1)
    if group_size < 2:
        raise ValueError("RLOO requires at least two responses per prompt")
    return (rewards - rewards.mean(-1, keepdim=True)) * (group_size / (group_size - 1))


def rloo_loss(log_probs, response_mask, advantages):
    sequence_log_probs = log_probs.masked_fill(~response_mask, 0).sum(-1)
    return -(sequence_log_probs * advantages.detach()).mean()


@torch.no_grad()
def reinforce_plus_plus_advantages(token_rewards, response_mask, std_eps=1e-6):
    rewards = token_rewards.masked_fill(~response_mask, 0)
    returns = rewards.flip(-1).cumsum(-1).flip(-1)
    valid = returns[response_mask]
    advantages = torch.zeros_like(returns)
    advantages[response_mask] = _standardize(valid, std_eps)
    return advantages


def reinforce_plus_plus_loss(new_log_probs, old_log_probs, response_mask, advantages, clip_eps):
    return _clipped_response_loss(new_log_probs, old_log_probs, response_mask,
                                  advantages, clip_eps)


@torch.no_grad()
def reinforce_plus_plus_baseline_advantages(rewards, std_eps=1e-6):
    if rewards.size(-1) < 2:
        raise ValueError("REINFORCE++-Baseline requires at least two responses per prompt")
    return _standardize(rewards - rewards.mean(-1, keepdim=True), std_eps)


def reinforce_plus_plus_baseline_loss(new_log_probs, old_log_probs, ref_log_probs, response_mask,
                                      advantages, clip_eps, beta):
    policy = grpo_loss(new_log_probs, old_log_probs, response_mask, advantages, clip_eps)
    gap = (new_log_probs - ref_log_probs.detach()).masked_fill(~response_mask, 0)
    k2 = 0.5 * gap.square().sum(-1) / response_mask.sum(-1)
    return policy + beta * k2.mean()


def _standardize(values, std_eps):
    std, mean = torch.std_mean(values, correction=0)
    return (values - mean) / (std + std_eps)


def _clipped_response_loss(new_log_probs, old_log_probs, response_mask, advantages, clip_eps):
    log_ratio = (new_log_probs - old_log_probs.detach()).masked_fill(~response_mask, 0)
    credit = advantages.detach().expand_as(log_ratio).masked_fill(~response_mask, 0)
    gain = _clipped_gain(log_ratio, credit, clip_eps, clip_eps)
    per_response = gain.masked_fill(~response_mask, 0).sum(-1) / response_mask.sum(-1)
    return -per_response.mean()
