import torch


@torch.no_grad()
def turn_gae(rewards, values, next_values, terminated, truncated, gamma, lam):
    deltas = rewards + gamma * next_values.masked_fill(terminated, 0) - values
    resets = terminated | truncated
    advantages = torch.empty_like(deltas)
    carry = torch.zeros_like(deltas[:, 0])
    for t in reversed(range(deltas.size(1))):
        carry = deltas[:, t] + gamma * lam * carry.masked_fill(resets[:, t], 0)
        advantages[:, t] = carry
    return advantages, advantages + values


@torch.no_grad()
def vine_prefix_values(returns, mask):
    return returns.masked_fill(~mask, 0).sum(-1) / mask.sum(-1)


def split_actor_critic_targets(rewards, values, next_values, terminated, truncated, gamma, actor_lam):
    inputs = (rewards, values, next_values, terminated, truncated, gamma)
    actor_advantages, _ = turn_gae(*inputs, lam=actor_lam)
    _, critic_targets = turn_gae(*inputs, lam=1.)
    return actor_advantages, critic_targets
