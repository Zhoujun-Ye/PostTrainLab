"""25. 在策略蒸馏与教师路由 / On-Policy Distillation and Teacher Routing

Tutorial ZH: [第 13 章](../docs/zh/part2-post-training/ch13_opd.md)
Tutorial EN: [Chapter 13](../docs/en/part2-post-training/ch13_opd.md)
Tutorial ZH: [第 14 章](../docs/zh/part2-post-training/ch14_mopd.md)
Tutorial EN: [Chapter 14](../docs/en/part2-post-training/ch14_mopd.md)

概览：在学生前缀上比较局部与序列信号，再按领域选择教师。
Overview: Compare local and sequence credit on student prefixes and route teachers by domain.

测试 / Test: POSTTRAINLAB_TARGET=exercises bash run-test 25
参考解 / Solution: POSTTRAINLAB_TARGET=reference bash run-test 25
"""

import torch


def opd_reverse_kl(student_logits, teacher_logits, mask, ids=None):
    """比较局部反向 KL 的采样值与精确值。 / Compare sampled and exact local reverse KL.

    公式与步骤 / Formula & Steps
        固定学生前缀，按 ids 取学生与教师对数概率 s、t。
        On fixed student prefixes, gather student and teacher log-probs s and t at sampled ids.
        采样目标 / Sampled: mean_valid(exp(s - s.detach()) * (s - t).detach()).
        无 ids 时遍历词表。 / With ids=None, compute exact vocabulary KL:
        mean_valid(sum_v p_student(v) * (log p_student(v) - log p_teacher(v))).

    参数与形状 / Args & Shapes
        student_logits, teacher_logits: 对齐的 / aligned [B,T,V]; mask: bool [B,T].
        ids: 可选，当前学生策略采样的编号 / optional on-policy student IDs [B,T].

    返回 / Returns
        有效词元平均标量损失。 / Scalar loss averaged over valid tokens.

    约束与边界 / Rules & Edge Cases
        至少一个有效词元；冻结教师。 / Require at least one valid token and freeze the teacher.

    提示 / Hint
        更新前比率为 1，但它提供梯度。 / The unit ratio supplies the score gradient before the update.
    """
    student_log_probs = student_logits[mask].float().log_softmax(dim=-1) # [N, V]
    teacher_log_probs = teacher_logits.detach()[mask].float().log_softmax(dim=-1) # [N, V]

    if ids is None:
        student_probs = student_log_probs.exp() # [N, V]
        kl_per_token = (student_probs * (student_log_probs - teacher_log_probs)).sum(dim=-1) # [N]
        return kl_per_token.mean()

    sampled_ids = ids[mask].unsqueeze(-1) # [N, 1], N = number of valid tokens
    new_log_probs = student_log_probs.gather(-1, sampled_ids).squeeze(-1) # [N]
    target_log_probs = teacher_log_probs.gather(-1, sampled_ids).squeeze(-1) # [N]

    # The ratio is one numerically, but only its numerator tracks gradients.
    old_log_probs = new_log_probs.detach() # [N]
    advantages = target_log_probs - old_log_probs # [N]
    ratio = (new_log_probs - old_log_probs).exp() # [N]
    return -(ratio * advantages).mean()


@torch.no_grad()
def mopd_token_advantages(old, teacher, teacher_ids, mask):
    """按样本选择教师。 / Route each example to one teacher.

    公式与步骤 / Formula & Steps
        每行取指定教师的采样词元对数概率减去旧学生值。 / Use selected teacher minus old student log-probs for sampled tokens.

    参数与形状 / Args & Shapes
        old: [B,T]; teacher: [B,D,T]，每行 D 位教师 / D teachers per row.
        teacher_ids: 整数 / integer [B]; mask: bool [B,T]，标记动作 / marks actions.

    返回 / Returns
        脱离计算图的优势 [B,T]。 / Detached advantages [B,T].

    约束与边界 / Rules & Edge Cases
        非动作置零，不平均教师，不反传。 / Zero non-actions; no teacher averaging or backpropagation.

    提示 / Hint
        这是局部权重，不是精确序列 KL 梯度。 / This local weight is not the exact sequence-KL gradient.
    """
    rows = torch.arange(old.size(0), device=old.device)
    # Pair each row with its own teacher index, not all teacher indices.
    chosen_teacher = teacher[rows, teacher_ids]
    return opd_token_advantages(old, chosen_teacher, mask)


@torch.no_grad()
def opd_token_advantages(old, teacher, mask):
    """计算局部 OPD 权重。 / Compute local OPD weights.

    公式与步骤 / Formula & Steps
        同一学生前缀下，逐动作计算教师减学生。 / At matching student prefixes, use teacher - old for each sampled action.

    参数与形状 / Args & Shapes
        old, teacher: 旧学生与冻结教师的词元对数概率 [B,T]。
        Old student and frozen teacher token log-probs [B,T]; mask: bool [B,T] (动作 / actions).

    返回 / Returns
        脱离计算图的动作权重 [B,T]。 / Detached action weights [B,T].

    约束与边界 / Rules & Edge Cases
        非动作置零，两端均不反传。 / Zero non-actions; neither input receives gradients.

    提示 / Hint
        只看当前动作，不累加未来回报。 / Use the current gap, not reward-to-go.
    """
    return (teacher - old).masked_fill(~mask, 0)


@torch.no_grad()
def opd_sequence_advantages(old, teacher, mask):
    """计算序列反向 KL 的上升权重。 / Compute credit for sequence reverse-KL ascent.

    公式与步骤 / Formula & Steps
        在新采样的学生轨迹上，从 t 开始累加教师减学生的动作差值。
        On fresh student trajectories, sum teacher - old over actions at or after t.

    参数与形状 / Args & Shapes
        old, teacher: 采样词元对数概率 / sampled-token log-probs [B,T]; mask: bool [B,T]，标记动作 / marks actions.

    返回 / Returns
        脱离计算图的后续回报 [B,T]。 / Detached return-to-go [B,T].

    约束与边界 / Rules & Edge Cases
        跳过观测但不截断轨迹，观测处置零。 / Skip observations without ending the trace; output zero there.

    提示 / Hint
        不要让观测处的 NaN 影响之前的动作。 / Masked NaNs must not contaminate earlier actions.
    """
    gaps = opd_token_advantages(old, teacher, mask)
    # Observations contribute zero but do not break the suffix sum.
    return gaps.flip(-1).cumsum(-1).flip(-1).masked_fill(~mask, 0)


@torch.no_grad()
def hybrid_advantages(outcome, local, mask, weight):
    """融合 RLVR 与局部 OPD。 / Combine RLVR and local OPD credit.

    公式与步骤 / Formula & Steps
        每个动作共享结果分，再加局部项。 / For actions, use outcome + weight * local.

    参数与形状 / Args & Shapes
        outcome: 已中心化 / already centered [B]; local, bool mask: [B,T]; weight: 标量 / scalar.

    返回 / Returns
        脱离计算图的混合优势 [B,T]。 / Detached hybrid advantages [B,T].

    约束与边界 / Rules & Edge Cases
        非动作即使含 NaN 也置零。 / Zero non-actions even when local scores are NaN.

    提示 / Hint
        结果相同的回答仍可得到不同权重。 / Local gaps can distinguish responses with identical outcomes.
    """
    return (outcome[:, None] + weight * local).masked_fill(~mask, 0)
