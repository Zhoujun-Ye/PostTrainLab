"""34. 多轮策略目标 / Multi-Turn Policy Objectives

Tutorial ZH: [第 22 章](../docs/zh/part3-agentic-rl/ch22_agentic_mt_grpo.md)
Tutorial EN: [Chapter 22](../docs/en/part3-agentic-rl/ch22_agentic_mt_grpo.md)

概览 / Overview
比较按轮裁剪的 GSPO 变体和排除基础设施故障后按词元平均的 DAPO。
Compare a turn-level GSPO variant with token-mean DAPO after infrastructure fault filtering.

测试 / Test
    POSTTRAINLAB_TARGET=exercises bash run-test 34
    POSTTRAINLAB_TARGET=reference bash run-test 34
"""

import torch


def _clipped_gain(log_ratio, advantages, eps_low, eps_high):
    """比较裁剪前后的收益。 / Compare raw and clipped gains.

    公式与步骤 / Formula & Steps:
        取两种收益的较小值。 / Take the minimum of r*A and clipped_r*A, with r = exp(log_ratio).

    参数与形状 / Args & Shapes:
        对数比与优势逐项对应。 / Matching log_ratio and advantages tensors; scalar eps_low, eps_high.

    返回 / Returns:
        逐项收益。 / Elementwise gain with the input shape.

    约束与边界 / Rules & Edge Cases:
        上下界可不对称。 / Bounds 1-eps_low and 1+eps_high may be asymmetric.

    提示 / Hint:
        先乘带符号优势再比较。 / Compare after multiplying by the signed advantage.
    """
    ratio = log_ratio.exp()
    clipped = ratio.clamp(1 - eps_low, 1 + eps_high)
    return torch.minimum(ratio * advantages, clipped * advantages)


def turn_gspo_loss(new, old, action_mask, turn_ids, advantages, clip_eps):
    """每个非空动作轮次等权。 / Give each nonempty action turn equal weight.

    公式与步骤 / Formula & Steps:
        轮内先平均动作对数比，再取指数。每轮只做一次 PPO 裁剪决策。
        Per turn, r = exp(mean(new - old)) over actions. For turn advantage A, use one
        gain = min(r*A, clip(r, 1-clip_eps, 1+clip_eps)*A).

    参数与形状 / Args & Shapes:
        新旧对数概率、布尔动作掩码、整数轮号均为 [B,T]；轮号索引同行优势。
        new, old, bool action_mask and integer turn_ids: [B,T]. Each action token's turn ID
        indexes advantages [B,K] in its row. clip_eps is a scalar.

    返回 / Returns:
        非空轮次的平均负收益。 / Scalar negative mean gain over nonempty turns.

    约束与边界 / Rules & Edge Cases:
        非动作轮号可为 -1。忽略空轮，全空时返回可导零。仅 new 接收梯度。
        Non-actions may have ID -1. Skip empty turns; return a differentiable zero for an
        all-empty batch. Only new receives gradients.

    提示 / Hint:
        轮内比值 4 和 1/4 应合成 1。 / Ratios 4 and 1/4 in one turn should combine to 1.
    """
    # Use a legal index for observations; they add neither log ratio nor count.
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
    """按动作词元计算排除故障后的多轮 DAPO 损失。 / Compute fault-aware multi-turn DAPO.

    公式与步骤 / Formula & Steps:
        每题先剔除故障再将奖励减去组均值；跳过剩余奖励无差异的组。按距末轮的距离折扣。
        Remove faults before centering outcomes per prompt. Skip groups without reward contrast.
        A = (outcome - group_mean) * gamma ** (last_turn - turn), r = exp(new - old).
        使用非对称裁剪。 / Use gain = min(r*A, clip(r, 1-eps_low, 1+eps_high)*A).

    参数与形状 / Args & Shapes:
        新旧对数概率、动作掩码和从零开始的轮号均为 [B,G,T]（题目、轨迹、词元）。
        奖励和故障标志为 [B,G]，gamma、eps_low、eps_high 为标量。
        new and old log-probs, bool action_mask and zero-based integer turn_ids: [B,G,T].
        Scalar outcomes and bool faults: [B,G]. gamma, eps_low and eps_high are scalars.

    返回 / Returns:
        按活跃动作词元平均的负收益标量。 / Scalar negative mean gain over active action tokens.

    约束与边界 / Rules & Edge Cases:
        仅剔除基础设施故障，保留预算失败。忽略观测；每条正常轨迹都有动作。仅 new 可导。
        Exclude infrastructure faults (possibly NaN), not ordinary budget failures. Ignore
        observations (-1). Each nonfault row has actions. Only new gets gradients.
        没有活跃词元时返回可导零。 / No active tokens means a differentiable zero.

    提示 / Hint:
        末轮按轨迹确定，不按组确定。 / Find the last action turn separately for each trajectory.
    """
    rewards = outcomes.detach().masked_fill(faults, 0)
    count = (~faults).sum(1, keepdim=True)
    mean = rewards.sum(1, keepdim=True) / count.clamp_min(1)
    centered = (rewards - mean).masked_fill(faults, 0)
    valid = action_mask & ~faults.unsqueeze(-1)
    last = turn_ids.masked_fill(~valid, -1).amax(-1, keepdim=True)
    # Exclude faults from both extrema so a placeholder zero cannot create contrast.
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
