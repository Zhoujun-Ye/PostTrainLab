"""34. 多轮策略目标 / Multi-Turn Policy Objectives

Tutorial ZH: [第 22 章](../docs/zh/part3-agentic-rl/ch22_agentic_mt_grpo.md)
Tutorial EN: [Chapter 22](../docs/en/part3-agentic-rl/ch22_agentic_mt_grpo.md)

概览 / Overview
比较按轮裁剪的 GSPO 变体和排除基础设施故障后按词元平均的 DAPO。
Compare a turn-level GSPO variant with token-mean DAPO after infrastructure fault filtering.

测试 / Test
    POSTTRAINLAB_TARGET=exercises bash run-test 34
"""

from torch import Tensor


def turn_gspo_loss(new: Tensor, old: Tensor, action_mask: Tensor, turn_ids: Tensor,
                   advantages: Tensor, clip_eps: float) -> Tensor:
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
    raise NotImplementedError("TODO 34: turn-level GSPO")


def mt_dapo_loss(new: Tensor, old: Tensor, action_mask: Tensor, turn_ids: Tensor,
                 outcomes: Tensor, faults: Tensor, gamma: float, eps_low: float, eps_high: float) -> Tensor:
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
    raise NotImplementedError("TODO 34b: fault-aware multi-turn DAPO")
