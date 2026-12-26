"""2. 回答词元的对数概率 / Response Token Log-Probabilities

教程 / Tutorial:
    中文: docs/zh/part1-foundations/ch03_policy_gradient_baselines.md
    English: docs/en/part1-foundations/ch03_policy_gradient_baselines.md

背景 / Overview:
    因果模型在前一位置预测下一个 token。将分数对齐到回答本身，便于后续按 mask 聚合。
    A causal model predicts one token ahead. Align scores with the response before reducing them.

验证 / Test:
    POSTTRAINLAB_TARGET=reference bash run-test 2
"""

import torch
import torch.nn.functional as F


def response_log_probs(logits, input_ids, response_mask):
    """提取已采样回答的逐词对数概率。 / Score each sampled response token.

    公式与步骤 / Formula & Steps:
        用 t 处的词表分布为 t+1 处的实际 token 打分。
        For target i > 0, read log P(input_ids[i] | prefix) from logits at i-1.

    参数与形状 / Args & Shapes:
        - logits: [B, T, V] 浮点词表分数 / floating vocabulary scores
        - input_ids: [B, T] 有效整数词表 ID / valid integer vocabulary IDs
        - response_mask: bool [B, T] 采样位置，含 EOS，首列为假 / sampled tokens including EOS; first column false

    返回 / Returns:
        [B, T] 与 input_ids 对齐的可微分数，而非与 logits 对齐。
        Differentiable scores aligned with input_ids, not the predicting logits.

    约束与边界 / Rules & Edge Cases:
        提示、填充及无回答的整行严格为零。未计分的 logits 即使非有限，梯度也必须为零。
        Prompt, padding and response-free rows return exact zeros. Unscored logits may be
        nonfinite; their gradients must still be exactly zero.
        FP16/BF16 用 FP32 计算并返回，其他类型不变。
        Compute and return FP32 for FP16/BF16; otherwise preserve dtype.

    提示 / Hint:
        先确定哪些分布会参与归一化。 / Which distributions are safe to normalize?
    """
    if logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()
    valid = response_mask[:, 1:]
    # Mask before normalization so unused NaNs cannot reach backward.
    distributions = F.log_softmax(logits[:, :-1].masked_fill(~valid[..., None], 0), dim=-1)
    selected = distributions.gather(-1, input_ids[:, 1:, None]).squeeze(-1)
    selected = selected.masked_fill(~valid, 0)
    # No earlier logit predicts the first token.
    return F.pad(selected, (1, 0))
