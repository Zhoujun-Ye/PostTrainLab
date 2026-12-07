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
