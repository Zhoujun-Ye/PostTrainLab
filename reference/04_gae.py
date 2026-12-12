import torch


@torch.no_grad()
def gae(rewards, values, terminated, gamma, lam):
    next_values = values[:, 1:].masked_fill(terminated, 0)
    deltas = rewards + gamma * next_values - values[:, :-1]
    advantages = torch.empty_like(deltas)
    carry = torch.zeros_like(deltas[:, 0])
    for t in reversed(range(rewards.size(1))):
        carry = deltas[:, t] + gamma * lam * carry.masked_fill(terminated[:, t], 0)
        advantages[:, t] = carry
    return advantages, advantages + values[:, :-1]


@torch.no_grad()
def n_step_returns(rewards, values, terminated, gamma, n):
    if n < 1:
        raise ValueError("n must be positive")
    targets = torch.empty_like(rewards)
    for start in range(rewards.size(1)):
        end = min(start + n, rewards.size(1))
        result = values[:, end]
        for t in reversed(range(start, end)):
            result = rewards[:, t] + gamma * result.masked_fill(terminated[:, t], 0)
        targets[:, start] = result
    return targets
