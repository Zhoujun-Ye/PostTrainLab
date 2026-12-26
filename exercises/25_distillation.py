"""25. 在策略蒸馏与教师路由 / On-Policy Distillation and Teacher Routing

Tutorial ZH: [第 13 章](../docs/zh/part2-post-training/ch13_opd.md)
Tutorial EN: [Chapter 13](../docs/en/part2-post-training/ch13_opd.md)
Tutorial ZH: [第 14 章](../docs/zh/part2-post-training/ch14_mopd.md)
Tutorial EN: [Chapter 14](../docs/en/part2-post-training/ch14_mopd.md)

概览：在学生前缀上比较局部与序列信号，再按领域选择教师。
Overview: Compare local and sequence credit on student prefixes and route teachers by domain.

测试 / Test: POSTTRAINLAB_TARGET=exercises bash run-test 25
"""

from torch import Tensor


def opd_reverse_kl(student_logits: Tensor, teacher_logits: Tensor, mask: Tensor, ids: Tensor | None = None) -> Tensor:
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
    raise NotImplementedError("TODO 25a: OPD reverse KL")


def mopd_token_advantages(old: Tensor, teacher: Tensor, teacher_ids: Tensor, mask: Tensor) -> Tensor:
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
    raise NotImplementedError("TODO 25b: MOPD routed token advantages")


def opd_token_advantages(old: Tensor, teacher: Tensor, mask: Tensor) -> Tensor:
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
    raise NotImplementedError("TODO 25c: OPD sampled-token advantages")


def opd_sequence_advantages(old: Tensor, teacher: Tensor, mask: Tensor) -> Tensor:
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
    raise NotImplementedError("TODO 25d: sequence OPD credit")


def hybrid_advantages(outcome: Tensor, local: Tensor, mask: Tensor, weight: float) -> Tensor:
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
    raise NotImplementedError("TODO 25e: hybrid OPD and RLVR")
