"""19. 分组采样与筛选 / Group Sampling and Filtering

Tutorial ZH: ../docs/zh/part2-post-training/ch09_grpo.md
             ../docs/zh/part2-post-training/ch15_data_curriculum.md
Tutorial EN: ../docs/en/part2-post-training/ch09_grpo.md
             ../docs/en/part2-post-training/ch15_data_curriculum.md

概览 / Overview
    分析固定预算下混合组的数量和筛选后的提示分布。
    Study how filtering affects group yield and prompt frequencies under a fixed budget.

测试 / Test: POSTTRAINLAB_TARGET=exercises bash run-test 19
验证参考解 / Check solution: POSTTRAINLAB_TARGET=reference bash run-test 19
"""

import torch


@torch.no_grad()
def sampling_stats(p, proposal, group_size, budget):
    """估算固定预算内能保留多少混合组。Estimate mixed-group yield under a fixed budget.

    公式与步骤 / Formula & Steps
        每组独立尝试 G 次，既有成功又有失败才接受。排除全对和全错两种情况。
        A group of G independent trials is mixed unless all pass or all fail.
        按提示权重求平均接受率，再乘完整组数；全局筛选按接受概率重加权。
        Multiply the proposal-weighted acceptance rate by floor(budget/G)
        fresh groups. Reweight prompts by acceptance and normalize globally.

    参数与形状 / Args & Shapes
        p [N]：各提示通过率。Pass probability per prompt.
        proposal [N]：归一化提示权重。Normalized prompt weights.
        G = group_size：每组回答数。Responses per group. budget：总回答预算 / total draws.

    返回 / Returns
        依次返回三个脱离计算图的张量。Three detached tensors in order:
        混合概率 / mixed probabilities [N], 期望混合组数 / expected count (scalar),
        全局拒绝采样后的提示分布 / prompt distribution after global rejection [N].

    约束与边界 / Rules & Edge Cases
        G < 1 或 budget < 0 时抛出 ValueError。Raise ValueError for G < 1 or budget < 0.
        不可能接受时权重全为零。Use zero weights if acceptance is impossible.

    提示 / Hint
        G=1 不可能混合；预算余数不成组。A singleton cannot mix; leftover draws cannot form a group.
    """
    if group_size < 1 or budget < 0:
        raise ValueError("Invalid group size or budget")
    # Work on the smaller tail to preserve rare successes and failures.
    tail = torch.minimum(p, 1 - p)
    mixed = -(group_size * torch.log1p(-tail)).expm1() - tail.pow(group_size)
    if group_size == 1:
        mixed.zero_()
    mass = proposal * mixed
    rate = mass.sum()
    retained = mass / rate if rate > 0 else torch.zeros_like(mass)
    return mixed, rate * (budget // group_size), retained


@torch.no_grad()
def filter_gradients(mixed, proposal, updates):
    """比较三种筛选策略的期望更新。Compare expected updates under three filters.

    公式与步骤 / Formula & Steps
        1. 不筛选，非混合组贡献零。Unfiltered: unmixed groups contribute zero.
        2. 全局重采样，每次重新抽提示直到接受。Draw fresh prompts until accepted.
        3. 固定提示重试，直到该提示被接受。Retry the same prompt until accepted.

    参数与形状 / Args & Shapes
        mixed [N]：混合概率。Acceptance probabilities per prompt.
        proposal [N]：提示分布。Prompt sampling distribution.
        updates [N,D]：以混合组为条件的平均上升向量。
        Mean ascent vectors CONDITIONAL on a mixed group for each prompt.

    返回 / Returns
        按上述顺序返回三个不带梯度的期望向量。Three detached [D] expectations in that order.

    约束与边界 / Rules & Edge Cases
        各组等权，不加 KL。若正权重提示无法被接受，抛出 ValueError。
        Weight groups equally, without KL. Raise ValueError if any positive-mass
        prompt has zero acceptance probability.

    提示 / Hint
        哪种重试保留原提示分布？Which retry scheme preserves the original prompt distribution?
    """
    if ((mixed == 0) & (proposal > 0)).any():
        raise ValueError("Retrying an impossible prompt would never stop")
    # Fresh draws favor easy-to-accept prompts; fixed-prompt retries preserve proposal.
    accepted = mixed * proposal
    raw = accepted @ updates
    return raw, raw / accepted.sum(), proposal @ updates
