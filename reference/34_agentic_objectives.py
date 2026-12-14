import torch


def _clipped_gain(log_ratio, advantages, eps_low, eps_high):
    ratio = log_ratio.exp()
    clipped = ratio.clamp(1 - eps_low, 1 + eps_high)
    return torch.minimum(ratio * advantages, clipped * advantages)


def turn_gspo_loss(new, old, action_mask, turn_ids, advantages, clip_eps):
    turns = turn_ids.masked_fill(~action_mask, 0)
    token_log_ratio = (new - old.detach()).masked_fill(~action_mask, 0)
    log_sums = new.new_zeros(advantages.shape).scatter_add(1, turns, token_log_ratio)
    counts = torch.zeros_like(advantages, dtype=torch.long).scatter_add(1, turns, action_mask.long())
    valid = counts > 0
    if not valid.any():
        return new[action_mask].sum()
    turn_log_ratio = log_sums[valid] / counts[valid]
    return -_clipped_gain(turn_log_ratio, advantages.detach()[valid], clip_eps, clip_eps).mean()


def mt_dapo_loss(new, old, action_mask, turn_ids, outcomes, faults, gamma, eps_low, eps_high):
    rewards = outcomes.detach().masked_fill(faults, 0)
    count = (~faults).sum(1, keepdim=True)
    mean = rewards.sum(1, keepdim=True) / count.clamp_min(1)
    centered = (rewards - mean).masked_fill(faults, 0)
    valid = action_mask & ~faults.unsqueeze(-1)
    last = turn_ids.masked_fill(~valid, -1).amax(-1, keepdim=True)
    best = rewards.masked_fill(faults, -torch.inf).amax(1)
    worst = rewards.masked_fill(faults, torch.inf).amin(1)
    mixed = best > worst
    active = valid & mixed[:, None, None]
    if not active.any():
        return new[active].sum()
    distance = (last - turn_ids)[active]
    credit = centered.unsqueeze(-1).expand_as(new)[active] * gamma ** distance
    log_ratio = new[active] - old.detach()[active]
    return -_clipped_gain(log_ratio, credit, eps_low, eps_high).mean()
