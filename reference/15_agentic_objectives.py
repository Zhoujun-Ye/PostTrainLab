import torch

from ._objectives import clipped_gain


def turn_gspo_loss(new, old, action_mask, turn_ids, advantages, clip_eps):
    turns = turn_ids.masked_fill(~action_mask, 0)
    token_log_ratio = (new - old.detach()).masked_fill(~action_mask, 0)
    log_sums = new.new_zeros(advantages.shape).scatter_add(1, turns, token_log_ratio)
    counts = torch.zeros_like(advantages, dtype=torch.long).scatter_add(1, turns, action_mask.long())
    valid = counts > 0
    if not valid.any():
        return new[action_mask].sum()
    turn_log_ratio = log_sums[valid] / counts[valid]
    return -clipped_gain(turn_log_ratio, advantages.detach()[valid], clip_eps, clip_eps).mean()
