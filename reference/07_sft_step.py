"""7. 微批量监督微调 / SFT with Microbatches

教程 / Tutorial:
    中文: docs/zh/part2-post-training/ch06_sft_midtraining.md
    English: docs/en/part2-post-training/ch06_sft_midtraining.md

背景 / Overview:
    拆分批次可以节省内存，但不能改变每个 token 的权重。独立实现，不导入其他练习。
    Microbatching should save memory without changing token weights. Do not import other exercises.

验证 / Test:
    POSTTRAINLAB_TARGET=reference bash run-test 7
"""

import torch
import torch.nn.functional as F


def sft_step(actor, optimizer, ids, mask, *, micro_batch_size=None):
    """用记录的回答完成一次微调。 / Take one SFT step on recorded responses.

    公式与步骤 / Formula & Steps:
        1. 清除旧梯度，对已有序列批量执行 teacher forcing，不生成新回答。
           Clear stale gradients before backward. Teacher-force recorded sequences
           in batched causal forwards; do not generate answers.
        2. 位置 i 预测 i+1，掩码作用于目标而不是输入。
           Position i predicts token i+1. Mask targets, not context inputs.
        3. 每个微批的交叉熵总和除以全批有效目标总数，累积梯度后只更新一次。
           Divide each microbatch's summed cross-entropy by one global valid-token
           count. Accumulate gradients and step once to minimize mean response-token loss.

    参数与形状 / Args & Shapes:
        - actor: 确定性因果模型，关闭 dropout / deterministic causal model, dropout off; logits [batch, L, V]
        - optimizer: 模型优化器 / actor optimizer
        - ids: [B, L] 已记录的整数词元序列 / recorded integer token IDs
        - mask: bool [B, L] 回答目标位置 / response target positions
        - micro_batch_size: int 每次前向的最大行数，None 表示整批 / row limit per forward, None for full batch

    返回 / Returns:
        不带梯度的更新前标量损失。 / Detached scalar pre-step loss.

    约束与边界 / Rules & Edge Cases:
        若指定的 micro_batch_size < 1，抛出 ValueError。
        Raise ValueError if a supplied micro_batch_size is less than 1.
        忽略提示和右填充。无目标的行不计损失或数量；全部无效时返回零且跳过更新，即使有权重衰减。
        Ignore prompts and right padding. Rows without targets contribute neither
        loss nor count. If all targets are masked, return zero without stepping,
        even with weight decay.
        模型可输出 FP16/BF16；概率、分数及损失用 FP32 计算。
        Compute probabilities, scores and losses in float32 even for FP16/BF16 outputs.

    提示 / Hint:
        比较有效目标数不同的两个微批。 / Should two microbatches with unequal token counts weigh equally?
    """
    size = ids.size(0) if micro_batch_size is None else micro_batch_size
    if size < 1:
        raise ValueError("Expected positive microbatch size")
    optimizer.zero_grad(set_to_none=True)
    # Position zero has no predicting context. Count targets before splitting.
    count = mask[:, 1:].sum()
    total = torch.zeros((), device=ids.device)
    if not count:
        # Skipping the step also prevents decoupled weight decay.
        return total
    for tokens, valid in zip(ids.split(size), mask[:, 1:].split(size)):
        if not valid.any():
            continue
        logits = actor(tokens[:, :-1])[valid].float()
        # A shared denominator makes the gradients add up to the full-batch mean.
        loss = F.cross_entropy(logits, tokens[:, 1:][valid], reduction="sum") / count
        loss.backward()
        total += loss.detach()
    optimizer.step()
    return total
