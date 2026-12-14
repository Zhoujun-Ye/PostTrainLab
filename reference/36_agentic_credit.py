import torch


@torch.no_grad()
def tree_branch_advantages(leaf_returns, mask):
    branch_totals = leaf_returns.masked_fill(~mask, 0).sum(-1)
    visits = mask.sum(-1)
    return branch_totals / visits - branch_totals.sum() / visits.sum()


@torch.no_grad()
def gigpo_advantages(returns, anchors, mask, episode_advantages, step_weight, std_eps=1e-6):
    local = torch.zeros_like(returns)
    for task in range(returns.size(0)):
        for state in anchors[task][mask[task]].unique():
            group = (anchors[task] == state) & mask[task]
            outcomes = returns[task][group]
            std, mean = torch.std_mean(outcomes, correction=0)
            local[task][group] = (outcomes - mean) / (std + std_eps)
    credit = episode_advantages[..., None] + step_weight * local
    return credit.masked_fill(~mask, 0)
