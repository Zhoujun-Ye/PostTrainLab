"""12. KL 的数值与梯度 / KL Values and Gradients

Tutorial ZH: ../docs/zh/part2-post-training/ch07_ppo.md
             ../docs/zh/appendix/appendix_a_theoretical_synthesis.md
Tutorial EN: ../docs/en/part2-post-training/ch07_ppo.md
             ../docs/en/appendix/appendix_a_theoretical_synthesis.md

概览 / Overview
    枚举词表，观察冻结采样权重如何改变梯度。
    Enumerate the vocabulary to see how freezing sampling weights changes gradients.

测试 / Test: POSTTRAINLAB_TARGET=exercises bash run-test 12
验证参考解 / Check solution: POSTTRAINLAB_TARGET=reference bash run-test 12
"""

def kl_objectives(logits, reference):
    """精确比较三种 KL 目标。Compare three KL objectives exactly.

    公式与步骤 / Formula & Steps
        按词表求和，再对批次求均值。Sum over tokens, then average over the batch.
        正向 / Forward: KL(q||p). 反向 / Reverse: KL(p||q).
        采样型 / Sampled k3: E_p[u - log(u) - 1], u = q/p.

    参数与形状 / Args & Shapes
        logits, reference [B,V]：当前策略 p 和冻结参考 q 的未归一化分数。
        Current policy p and frozen reference q are defined by these logits.

    返回 / Returns
        依次返回三个标量均值。Three scalar means in order: forward, reverse, k3.

    约束与边界 / Rules & Edge Cases
        使用适中的有限值，枚举所有词元，不做蒙特卡洛采样。
        Use finite, moderate logits and exact enumeration, not Monte Carlo.
        仅在 k3 中冻结 p 的采样权重，保留 u 内的梯度；q 始终冻结。
        Only for k3, freeze the sampling weights but not p inside u. Always freeze q.

    提示 / Hint
        分别比较数值和梯度。Equal values need not imply equal gradients.
    """
    log_p = logits.log_softmax(-1)
    log_q = reference.detach().log_softmax(-1)
    gap = log_q - log_p
    forward = (log_q.exp() * gap).sum(-1)
    reverse = -(log_p.exp() * gap).sum(-1)
    # Freeze the sampling distribution, not the policy inside the likelihood ratio.
    k3 = (log_p.detach().exp() * (gap.expm1() - gap)).sum(-1)
    return forward.mean(), reverse.mean(), k3.mean()


def reward_kl_surrogate(logits, reference):
    """构造冻结奖励的策略梯度损失。Build a policy-gradient loss for fixed rewards.

    公式与步骤 / Formula & Steps
        在刚采样的策略 p 下精确枚举，最大化奖励 R = log q - log p。
        At a fresh policy p, enumerate tokens exactly. Minimize the negative
        expectation under p of R times log p to perform reward ascent.

    参数与形状 / Args & Shapes
        logits, reference [B,V]：当前策略 p 与参考 q 的 logits。
        Logits for current policy p and reference q, one row per distribution.

    返回 / Returns
        词表求和后取批均值。Scalar loss: sum over vocabulary, mean over batch.

    约束与边界 / Rules & Edge Cases
        冻结采样概率和奖励，只对乘在奖励上的 log p 求导。
        Hold sampling probabilities and rewards fixed; differentiate only
        the log p multiplying the reward.

    提示 / Hint
        与两种 KL 比较梯度，而非损失值。Compare gradients, not scalar values, to both KLs.
    """
    log_p = logits.log_softmax(-1)
    # The reward is a coefficient; only the final log-prob supplies the gradient.
    reward = reference.detach().log_softmax(-1) - log_p.detach()
    return -(log_p.detach().exp() * reward * log_p).sum(-1).mean()
