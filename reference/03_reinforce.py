import torch


def reinforce_loss(log_probs, response_mask, rewards, baseline=0.0):
    sequence_log_probs = log_probs.masked_fill(~response_mask, 0).sum(dim=-1)
    advantages = rewards.detach() - baseline
    return -(sequence_log_probs * advantages).mean()


@torch.no_grad()
def optimal_baseline(rewards, scores):
    weights = scores.square().sum(-1)
    if not weights.any():
        return rewards.new_zeros(())
    return (weights * rewards).sum() / weights.sum()


@torch.no_grad()
def centered_gradients(rewards, scores):
    n = rewards.numel()
    if n < 2:
        raise ValueError("Leave-one-out needs at least two samples")
    centered = rewards - rewards.mean()
    inclusive = (centered[:, None] * scores).mean(0)
    return inclusive, inclusive * (n / (n - 1))
