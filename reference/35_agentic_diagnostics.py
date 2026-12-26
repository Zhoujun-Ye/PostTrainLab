"""35. 策略梯度权重诊断 / Policy Gradient Weight Diagnostics

Tutorial ZH: [第 22 章](../docs/zh/part3-agentic-rl/ch22_agentic_mt_grpo.md)
Tutorial EN: [Chapter 22](../docs/en/part3-agentic-rl/ch22_agentic_mt_grpo.md)

概览 / Overview
在乘以共享网络的雅可比矩阵之前，比较两种归约如何分配任务权重。
Compare how two reductions weight tasks before applying shared network Jacobians.

测试 / Test
    POSTTRAINLAB_TARGET=exercises bash run-test 35
    POSTTRAINLAB_TARGET=reference bash run-test 35
"""

import torch


@torch.no_grad()
def token_coefficients(action_mask, turn_ids, credit):
    """求同策略、裁剪前的上升系数。 / Find on-policy ascent coefficients before clipping.

    公式与步骤 / Formula & Steps:
        在 new == old 处计算 dJ/dlogp。DAPO 按动作词元均分，GSPO 先按非空轮均分再在轮内均分。
        At ratio one, divide signed credit by the total action count for token-mean DAPO.
        For GSPO divide by the total nonempty turn count and then by the local turn length.

    参数与形状 / Args & Shapes:
        布尔动作掩码和从零开始的轮号对应每个词元；每条轨迹有一个带符号优势。
        Bool action_mask and zero-based integer turn_ids [B,T]; signed episode credit [B].

    返回 / Returns:
        依次返回脱离计算图的 DAPO 和 GSPO 系数。 / Detached (DAPO, GSPO) tensors, each [B,T].

    约束与边界 / Rules & Edge Cases:
        观测为 -1，系数置零。轮号允许跳号，不同轨迹的同号轮次独立。全空返回全零。
        Zero observation positions (-1). Ignore numbering gaps and keep equal IDs in different
        episodes separate. All-empty batches give two zero tensors.

    提示 / Hint:
        注意上升目标与损失的符号相反。 / Differentiate the objective, not its negative loss.
    """
    tokens = torch.zeros_like(action_mask, dtype=credit.dtype)
    turns = torch.zeros_like(tokens)
    if not action_mask.any():
        return tokens, turns
    rows, cols = action_mask.nonzero(as_tuple=True)
    # A turn is identified by its episode as well as its local ID.
    keys = torch.stack((rows, turn_ids[rows, cols]), dim=1)
    _, inverse, counts = keys.unique(dim=0, return_inverse=True, return_counts=True)
    tokens[rows, cols] = credit[rows] / rows.numel()
    turns[rows, cols] = credit[rows] / (counts.numel() * counts[inverse])
    return tokens, turns


@torch.no_grad()
def task_shares(coefficients, task_ids, num_tasks):
    """衡量各任务的绝对权重占比。 / Measure each task's share of absolute weight.

    公式与步骤 / Formula & Steps:
        先取每个系数的绝对值，再按任务求和并除以总量。
        Sum individual magnitudes by task, then normalize by total absolute mass.

    参数与形状 / Args & Shapes:
        coefficients 为词元系数，task_ids 为每条轨迹的任务，num_tasks 为任务总数。
        Token coefficients [B,T], integer task_ids [B], integer num_tasks.

    返回 / Returns:
        各任务的归一化份额。 / Normalized shares [num_tasks].

    约束与边界 / Rules & Edge Cases:
        空任务为零，总量为零时全为零。 / Empty tasks get zero; a zero total gives all zeros.

    提示 / Hint:
        正负权重不抵消。衡量的是标量权重，不是参数梯度范数。
        Opposite signs do not cancel. This measures scalar mass, not a parameter gradient norm.
    """
    mass = coefficients.new_zeros(num_tasks)
    # Take magnitudes before summation to avoid cancellation.
    mass.scatter_add_(0, task_ids, coefficients.abs().sum(1))
    return mass / mass.sum() if mass.any() else mass
