"""13. DPO 偏好损失 / DPO Preference Loss

Tutorial ZH: ../docs/zh/part2-post-training/ch08_dpo.md
Tutorial EN: ../docs/en/part2-post-training/ch08_dpo.md

概览 / Overview
    比较策略和参考模型对同一对回答的偏好。
    Compare how strongly the policy and reference prefer one answer over another.

测试 / Test: POSTTRAINLAB_TARGET=exercises bash run-test 13
验证参考解 / Check solution: POSTTRAINLAB_TARGET=reference bash run-test 13
"""

import torch.nn.functional as F


def dpo_loss(policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta):
    """计算成对偏好的平均损失。Compute mean pairwise DPO loss.

    公式与步骤 / Formula & Steps
        偏好差为优选减拒选。For each model, margin = chosen minus rejected.
        每对损失 / Pair loss: -log sigmoid(beta * (policy margin - reference margin)).

    参数与形状 / Args & Shapes
        policy_chosen, policy_rejected, ref_chosen, ref_rejected: [B].
        每项是回答词元对数概率之和。Each entry sums log-probs over response tokens.
        beta：缩放两个偏好差之差。Scale the difference between margins.

    返回 / Returns
        对 B 对回答取平均。Scalar mean over B pairs.

    约束与边界 / Rules & Edge Cases
        不做标签平滑；仅两个策略输入接收梯度。大幅度有限偏好差下结果仍须有限。
        No label smoothing. Freeze both reference inputs; only policy inputs
        receive gradients. Keep the result finite for large finite margins.

    提示 / Hint
        两个偏好差相等时损失为 log 2。Equal margins give a loss of log 2.
    """
    policy_gap = policy_chosen - policy_rejected
    reference_gap = ref_chosen.detach() - ref_rejected.detach()
    # Log-space evaluation keeps a strongly disfavored pair finite.
    return -F.logsigmoid(beta * (policy_gap - reference_gap)).mean()
