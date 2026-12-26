"""10. 采样 KL 与奖励塑形 / Sampled KL and Reward Shaping

教程 / Tutorial:
    中文: docs/zh/part2-post-training/ch07_ppo.md
    English: docs/en/part2-post-training/ch07_ppo.md

背景 / Overview:
    用策略样本估计相对参考模型的 KL，再将逐词惩罚与终局得分合成 RLHF 奖励。
    Estimate KL to a reference model from policy samples, then combine token penalties and terminal scores for RLHF.

验证 / Test:
    POSTTRAINLAB_TARGET=exercises bash run-test 10
"""

import torch
from torch import Tensor


def sampled_kl(log_p: Tensor, log_q: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
    """估计逐词 KL(p || q)。 / Estimate token-level KL(p || q).

    公式与步骤 / Formula & Steps:
        从 p 采样，用固定参考 q 构造控制变量。令 d = log q - log p。
        For tokens drawn from p, use fixed q and the ratio q/p as a control variate:
        k1 = log p - log q, k3 = exp(d) - 1 - d, where d = log q - log p.

    参数与形状 / Args & Shapes:
        - log_p: [B, T] 采样策略浮点对数概率 / floating sampling-policy log-probabilities
        - log_q: [B, T] 相同 token 的浮点参考对数概率 / floating reference log-probabilities for the same tokens
        - mask: bool [B, T] 有效位置 / valid positions

    返回 / Returns:
        (k1, k3)：两个不带梯度的 [B, T] 估计，k3 非负。
        Two detached [B, T] estimates; k3 is nonnegative.

    约束与边界 / Rules & Edge Cases:
        无效位置即使输入非有限也严格返回零。保留 FP64，避免极小对数比下丢失精度。
        Return exact zeros at invalid positions even for nonfinite padding. Preserve
        FP64 precision for very small log ratios.

    提示 / Hint:
        当 d 接近零时，哪两项几乎抵消？ / Which terms nearly cancel as d approaches zero?
    """
    raise NotImplementedError("TODO 10: sampled_kl")


def shape_token_rewards(kl: Tensor, scores: Tensor, mask: Tensor, beta: float) -> Tensor:
    """组合逐词惩罚与终局奖励。 / Combine token penalties with a terminal reward.

    公式与步骤 / Formula & Steps:
        每个有效位置先计入 -beta * kl，再仅在每行最后一个有效位置加上该行得分。
        Apply -beta * kl at every valid token. Add the row score once, only at its
        last valid token.

    参数与形状 / Args & Shapes:
        - kl: [B, T] 逐词浮点 KL 估计 / floating token KL estimates
        - scores: [B] 浮点回答得分 / floating response scores
        - mask: bool [B, T] 有效位置 / valid positions
        - beta: float KL 惩罚系数 / KL penalty coefficient

    返回 / Returns:
        不带梯度的 [B, T] RLHF 奖励。 / Detached [B, T] RLHF rewards.

    约束与边界 / Rules & Edge Cases:
        掩码可以不连续，末个有效位置未必在末列。空行忽略得分，即使非有限；屏蔽处始终为零。
        Masks may contain gaps; the last valid token need not be in the final column.
        Ignore even nonfinite scores on empty rows. Masked entries are zero even for nonfinite KL.

    提示 / Hint:
        有效数量能唯一确定最后的位置吗？ / Does the valid count identify the last position?
    """
    raise NotImplementedError("TODO 10: shape_token_rewards")
