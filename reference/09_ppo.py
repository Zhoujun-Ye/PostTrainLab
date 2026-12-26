"""9. 近端策略优化 / PPO-Clip

教程 / Tutorial:
    中文: docs/zh/part2-post-training/ch07_ppo.md
    English: docs/en/part2-post-training/ch07_ppo.md

背景 / Overview:
    比较 actor 与 critic 的裁剪目标，用熵和裁剪比例诊断策略变化。
    Compare actor and critic clipping objectives. Use entropy and clipping fractions to diagnose policy changes.

验证 / Test:
    POSTTRAINLAB_TARGET=reference bash run-test 9
"""

import torch


def _clipped_gain(log_ratio, advantages, eps_low, eps_high):
    ratio = log_ratio.exp()
    clipped = ratio.clamp(1 - eps_low, 1 + eps_high)
    # Compare gains, not ratios: a negative advantage reverses the ordering.
    return torch.minimum(ratio * advantages, clipped * advantages)


def ppo_policy_loss(new_log_probs, old_log_probs, advantages, clip_eps):
    """计算悲观裁剪策略损失。 / Compute the pessimistic clipped policy loss.

    公式与步骤 / Formula & Steps:
        概率比以 1 为中心对称裁剪，逐项选择较小收益。
        Clip the probability ratio symmetrically around one and take the smaller gain:
        r = exp(new_log_probs - old_log_probs), c = clip(r, 1-eps, 1+eps)
        L = -mean(min(r A, c A)).

    参数与形状 / Args & Shapes:
        - new_log_probs: [N] 当前策略浮点对数概率 / current floating log-probabilities
        - old_log_probs: [N] 旧策略浮点对数概率 / previous floating log-probabilities
        - advantages: [N] 浮点优势 A / floating advantages A
        - clip_eps: float 裁剪半宽 eps / band half-width eps

    返回 / Returns:
        全部 N 个有效项的标量损失，仅 new_log_probs 接收梯度。
        Scalar loss averaged over N valid items; only new_log_probs receive gradients.

    约束与边界 / Rules & Edge Cases:
        即使 requires_grad=True，也固定旧对数概率和优势。正负优势均需考虑。
        Hold old_log_probs and advantages fixed even with requires_grad=True.
        Handle both positive and negative advantages.

    提示 / Hint:
        乘以负数后大小关系如何变化？ / What happens to the ordering when A is negative?
    """
    # Only the current policy should receive gradients.
    gain = _clipped_gain(new_log_probs - old_log_probs.detach(), advantages.detach(), clip_eps, clip_eps)
    return -gain.mean()


def ppo_value_loss(values, old_values, targets, mask, clip_eps):
    """计算裁剪价值损失。 / Compute clipped critic loss.

    公式与步骤 / Formula & Steps:
        围绕旧价值裁剪新预测，逐 token 取较大的平方误差。
        Clip predictions around old values and keep the larger squared error per token:
        C = clip(V, V_old - eps, V_old + eps)
        L = 0.5 * mean_valid(max((V - target)², (C - target)²)).

    参数与形状 / Args & Shapes:
        - values: [B, T] 当前浮点预测 V / current floating predictions V
        - old_values: [B, T] 旧浮点预测 / previous floating predictions
        - targets: [B, T] 浮点回归目标 / floating regression targets
        - mask: bool [B, T] 有效位置 / valid positions
        - clip_eps: float 价值变化上限 eps / clipping radius eps

    返回 / Returns:
        含 1/2 系数的标量损失，仅 values 接收梯度。
        Scalar loss with factor 1/2; gradients flow only into values.

    约束与边界 / Rules & Edge Cases:
        至少一个位置有效。排除填充，固定旧值和目标，只对有效 token 求平均。
        At least one position is valid. Exclude padding, freeze old values and
        targets, and average only over valid tokens.

    提示 / Hint:
        先比较误差还是先平均？ / Would comparing batch means pick the same errors?
    """
    values, old, target = values[mask], old_values.detach()[mask], targets.detach()[mask]
    clipped = old + (values - old).clamp(-clip_eps, clip_eps)
    # Take the worse error per token before averaging.
    return 0.5 * torch.maximum((values - target).square(), (clipped - target).square()).mean()


def masked_entropy(logits, mask):
    """计算有效位置的平均香农熵。 / Measure mean Shannon entropy at valid positions.

    公式与步骤 / Formula & Steps:
        每个位置对整个词表求和，再对有效位置平均。
        Sum over the full vocabulary, not just the sampled token, then average:
        H = mean_valid(-sum_v p_v log p_v).

    参数与形状 / Args & Shapes:
        - logits: [B, T, V] 浮点词表分数 / floating vocabulary scores
        - mask: bool [B, T] 有效位置 / valid positions

    返回 / Returns:
        以 nat 为单位的可微标量，填充位置梯度为零。
        Differentiable scalar in nats; padding has zero gradient.

    约束与边界 / Rules & Edge Cases:
        至少一个位置有效。在 softmax 前排除填充。禁用词元的 logit 为 -inf，熵贡献和梯度均为零。
        At least one position is valid. Ignore padding before softmax. A forbidden
        token (logit -inf) contributes neither entropy nor gradient.

    提示 / Hint:
        区分数学极限与浮点乘法。 / Is the limit of p log p at zero safe to multiply directly?
    """
    log_p = logits[mask].log_softmax(-1)
    # Use the limiting zero contribution instead of multiplying zero by -inf.
    return -(log_p.exp() * log_p.masked_fill(log_p.isneginf(), 0)).sum(-1).mean()


@torch.no_grad()
def clip_fractions(new, old, advantages, clip_eps):
    """区分越界比例和裁剪致平比例。 / Distinguish out-of-band ratios from flattened gains.

    公式与步骤 / Formula & Steps:
        令 r = exp(new - old)。统计越界项，再统计裁剪使收益变平的项。
        Count ratios outside [1-eps, 1+eps], then cases where clipping flattens
        the gain: above the band for positive advantages or below it for negative ones.

    参数与形状 / Args & Shapes:
        - new, old: [N] 新旧策略浮点对数概率 / paired floating policy log-probabilities
        - advantages: [N] 浮点优势 / floating advantages
        - clip_eps: float 裁剪半宽 eps / band half-width eps

    返回 / Returns:
        (outside_band, flattened_by_clip)：两个不带梯度的标量比例。
        Two detached scalar fractions in that order.

    约束与边界 / Rules & Edge Cases:
        两个分母均为全部 N > 0 项。严格比较，边界不算越界，零优势不算被裁剪致平。
        Use all N > 0 pairs in both denominators. Use strict inequalities;
        endpoints are inside and zero advantage never counts as flattened.

    提示 / Hint:
        同一越界比率配上相反优势会怎样？ / Try the same outside ratio with opposite signs of advantage.
    """
    ratio = (new - old).exp()
    low, high = ratio < 1 - clip_eps, ratio > 1 + clip_eps
    # Only improvements past the bound are flattened.
    flat = (low & (advantages < 0)) | (high & (advantages > 0))
    return (low | high).to(new.dtype).mean(), flat.to(new.dtype).mean()
