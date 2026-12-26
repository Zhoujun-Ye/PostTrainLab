"""29. 采样策略偏差校正 / Rollout Policy Correction

Tutorial ZH: [第 17 章](../docs/zh/part2-post-training/ch17_rl_systems_infra.md)
Tutorial EN: [Chapter 17](../docs/en/part2-post-training/ch17_rl_systems_infra.md)

概览：用截断重要性采样校正生成与训练策略之间的差异。
Overview: Use truncated importance sampling (TIS) to correct a rollout/training policy mismatch.

测试 / Test: POSTTRAINLAB_TARGET=exercises bash run-test 29
参考解 / Solution: POSTTRAINLAB_TARGET=reference bash run-test 29
"""

import math

import torch


@torch.no_grad()
def token_tis_weights(old, rollout, mask, cap):
    """计算逐词元截断重要性权重。 / Compute token-level TIS weights.

    公式与步骤 / Formula & Steps
        用旧训练策略概率除以采样策略概率。 / Use the old/rollout ratio: min(exp(old - rollout), cap).

    参数与形状 / Args & Shapes
        old, rollout: 冻结的词元对数概率 / frozen token log-probs [B,T]; mask: bool [B,T]; cap > 0.

    返回 / Returns
        脱离计算图的权重 [B,T]。 / Detached weights [B,T].

    约束与边界 / Rules & Edge Cases
        屏蔽位置为零，只截上界，不设下界也不拒样。 / Zero masked weights; no lower truncation or rejection.

    提示 / Hint
        对数差很大时也要避免溢出。 / Consider overflow for large log-ratios.
    """
    log_ratio = (old - rollout).masked_fill(~mask, 0)
    # Cap in log space before exponentiating large policy gaps.
    return log_ratio.clamp(max=math.log(cap)).exp().masked_fill(~mask, 0)
