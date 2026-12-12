import torch


@torch.no_grad()
def discounted_returns(rewards, terminated, bootstrap, gamma):
    returns = torch.empty_like(rewards)
    carry = bootstrap
    for t in reversed(range(rewards.size(1))):
        carry = rewards[:, t] + gamma * carry.masked_fill(terminated[:, t], 0)
        returns[:, t] = carry
    return returns
