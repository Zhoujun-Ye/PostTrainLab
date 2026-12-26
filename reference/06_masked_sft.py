"""6. 仅监督回答的微调损失 / Completion-Only SFT Loss

教程 / Tutorial:
    中文: docs/zh/part2-post-training/ch06_sft_midtraining.md
    English: docs/en/part2-post-training/ch06_sft_midtraining.md

背景 / Overview:
    提示提供上下文，只有指定的回答 token 提供监督。区分预测位置与标签位置。
    The prompt provides context, but only selected completion tokens provide supervision. Predictions precede their labels.

验证 / Test:
    POSTTRAINLAB_TARGET=reference bash run-test 6
"""

import torch
import torch.nn.functional as F


def masked_sft_loss(logits, labels, ignore_index=-100):
    """计算有效目标的平均交叉熵。 / Average cross-entropy over supervised targets.

    公式与步骤 / Formula & Steps:
        用 t-1 的 logits 预测 t 的标签，汇总全部有效目标的负对数概率。
        Predict label t from logits at t-1. Divide total negative log-likelihood
        by the number of supervised next-token targets across the entire batch.

    参数与形状 / Args & Shapes:
        - logits: [B, T, V] 浮点词表分数 / floating vocabulary scores
        - labels: [B, T] 整数词表 ID 或忽略值 / integer vocabulary IDs or ignore_index
        - ignore_index: int 提示及填充的已有标记，默认 -100 / existing prompt and padding marker, default -100

    返回 / Returns:
        可微标量损失；未参与预测的 logits 梯度为零。
        Differentiable scalar loss with zero gradients for unused logits.

    约束与边界 / Rules & Edge Cases:
        忽略首列标签及所有忽略标记。不要除以批大小或按回答长度分别平均。
        Skip the first label column and all ignored targets.
        Do not divide by batch size or average responses separately.
        无有效目标时返回可微零，所有 logits 梯度为零。FP16/BF16 均用 FP32 计算并返回。
        With no valid targets, return differentiable zero with zero logits gradients.
        Compute and return FP32 for FP16/BF16, including the empty case.

    提示 / Hint:
        空集合的和与均值有何不同？ / How do a sum and a mean differ on an empty selection?
    """
    targets = labels[:, 1:]
    mask = targets != ignore_index
    # The mask belongs to targets one position ahead of the logits.
    valid_logits = logits[:, :-1][mask]
    if valid_logits.dtype in (torch.float16, torch.bfloat16):
        valid_logits = valid_logits.float()
    if not valid_logits.numel():
        # An empty sum stays connected to logits without dividing by zero.
        return valid_logits.sum()
    return F.cross_entropy(valid_logits, targets[mask])
