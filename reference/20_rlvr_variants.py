"""20. RLVR 目标函数变体 / RLVR Objective Variants

Tutorial ZH: [第 10 章](../docs/zh/part2-post-training/ch10_dapo_drgrpo.md)
Tutorial EN: [Chapter 10](../docs/en/part2-post-training/ch10_dapo_drgrpo.md)
Tutorial ZH: [第 11 章](../docs/zh/part2-post-training/ch11_gspo.md)
Tutorial EN: [Chapter 11](../docs/en/part2-post-training/ch11_gspo.md)
Tutorial ZH: [第 12 章](../docs/zh/part2-post-training/ch12_cispo.md)
Tutorial EN: [Chapter 12](../docs/en/part2-post-training/ch12_cispo.md)

概览：固定采样结果，比较四种目标的裁剪单位和分母。
Overview: Compare clipping units and denominators on the same rollouts.

测试 / Test: POSTTRAINLAB_TARGET=exercises bash run-test 20
参考解 / Solution: POSTTRAINLAB_TARGET=reference bash run-test 20
"""

import math

import torch


def _clipped_gain(log_ratio, advantages, eps_low, eps_high):
    ratio = log_ratio.exp()
    clipped = ratio.clamp(1 - eps_low, 1 + eps_high)
    # Compare gains, not ratios: negative credit reverses the ordering.
    return torch.minimum(ratio * advantages, clipped * advantages)


def informative_groups(passed):
    """筛选有对比信号的提示组。 / Identify prompts with contrasting outcomes.

    公式与步骤 / Formula & Steps
        一组中既有通过也有失败才保留。 / Keep a group iff it has both a pass and a failure.

    参数与形状 / Args & Shapes
        passed: bool [B,G]，每个提示有 G 次尝试。 / G attempts per prompt.

    返回 / Returns
        bool [B]，每组一个标记。 / One flag per group.

    约束与边界 / Rules & Edge Cases
        全对、全错均剔除。 / Reject both unanimous outcomes.

    提示 / Hint
        沿尝试维判断，不跨提示比较。 / Compare attempts within each prompt.
    """
    return passed.any(-1) & ~passed.all(-1)


def dapo_loss(new, old, mask, advantages, keep, eps_low, eps_high):
    """计算 DAPO 词元损失。 / Compute the DAPO token loss.

    公式与步骤 / Formula & Steps
        r = exp(new - old), c = clip(r, 1-eps_low, 1+eps_high).
        对保留组的有效词元求平均。 / Over active tokens, minimize -mean(min(r*A, c*A)).

    参数与形状 / Args & Shapes
        new, old: 对数概率 / log-probs [B,G,T]; mask: bool [B,G,T].
        advantages (A): [B,G]; keep: bool [B]; eps_low, eps_high: 下、上容差 / lower and upper tolerances.

    返回 / Returns
        标量损失，仅 new 接收梯度。 / Scalar loss; gradients only to new.

    约束与边界 / Rules & Edge Cases
        无有效词元时返回可微的零。 / Return a differentiable zero if no tokens remain.

    提示 / Hint
        mask 可排除工具观测；keep 排除整组。 / mask can exclude tool observations; keep gates whole groups.
    """
    active = mask & keep[:, None, None]
    new_valid = new[active]
    if not new_valid.numel():
        # An empty sum stays connected to new for backward.
        return new_valid.sum()
    log_ratio = new_valid - old.detach()[active]
    credit = advantages.detach()[..., None].expand_as(new)[active]
    return -_clipped_gain(log_ratio, credit, eps_low, eps_high).mean()


def dr_grpo_loss(new, old, mask, rewards, clip_eps, max_completion_length):
    """计算 Dr. GRPO 损失。 / Compute the Dr. GRPO loss.

    公式与步骤 / Formula & Steps
        组内中心化，不除以标准差。 / Center rewards per prompt without scaling: A = reward - group mean.
        r = exp(new - old), c = clip(r, 1-clip_eps, 1+clip_eps).
        对有效词元求和。 / Sum over valid tokens: -sum(min(r*A, c*A)) / (B*G*max_completion_length).

    参数与形状 / Args & Shapes
        new, old: 对数概率 / log-probs [B,G,T]; mask: bool [B,G,T]; rewards: [B,G].

    返回 / Returns
        标量损失，仅 new 接收梯度。 / Scalar loss; gradients only to new.

    约束与边界 / Rules & Edge Cases
        配置长度至少为 T。 / Require max_completion_length >= T; clip_eps is symmetric (对称裁剪).

    提示 / Hint
        提前结束不改变分母。 / Early termination changes the numerator, not the denominator.
    """
    rewards = rewards.detach()
    advantages = rewards - rewards.mean(-1, keepdim=True)
    log_ratio = new[mask] - old.detach()[mask]
    credit = advantages[..., None].expand_as(new)[mask]
    gain = _clipped_gain(log_ratio, credit, clip_eps, clip_eps)
    return -gain.sum() / (new.size(0) * new.size(1) * max_completion_length)


def gspo_loss(new, old, mask, advantages, clip_eps):
    """按回答裁剪 GSPO 比率。 / Clip GSPO ratios per response.

    公式与步骤 / Formula & Steps
        对有效词元的比率取几何平均。 / Use the geometric mean: r = exp(mean_valid(new - old)).
        c = clip(r, 1-low, 1+high). 按回答平均 / Average over responses: -mean(min(r*A, c*A)).

    参数与形状 / Args & Shapes
        new, old: 对数概率 / log-probs [N,T]; mask: bool [N,T]; advantages (A): [N].

    返回 / Returns
        标量损失，仅 new 接收梯度。 / Scalar loss; gradients only to new.

    约束与边界 / Rules & Edge Cases
        每条回答至少一个有效词元。clip_eps 可为对称标量或非对称二元组。
        Each response has a valid token. Use a symmetric scalar or a (low, high) pair.

    提示 / Hint
        先聚合再裁剪。 / Aggregate before clipping, not after.
    """
    token_log_ratios = (new - old.detach()).masked_fill(~mask, 0)
    sequence_log_ratio = token_log_ratios.sum(-1) / mask.sum(-1)
    low, high = clip_eps if isinstance(clip_eps, tuple) else (clip_eps, clip_eps)
    return -_clipped_gain(sequence_log_ratio, advantages.detach(), low, high).mean()


def cispo_loss(new, old, mask, advantages, max_ratio):
    """冻结 CISPO 权重。 / Freeze the CISPO importance weights.

    公式与步骤 / Formula & Steps
        只设上限。 / Cap only from above: w = min(exp(new - old), max_ratio).
        有效词元上的策略梯度损失 / Policy-gradient loss: -mean_valid(w * advantages * new).

    参数与形状 / Args & Shapes
        new, old: 对数概率 / log-probs; advantages, bool mask: 均为 / all [N,T].

    返回 / Returns
        标量损失，仅 new 接收梯度。 / Scalar loss; gradients only to new.

    约束与边界 / Rules & Edge Cases
        max_ratio > 0，至少一个有效词元。 / At least one token must be valid.

    提示 / Hint
        截断权重不等于丢弃词元。 / Even capped tokens contribute through the explicit log-prob.
    """
    new_valid = new[mask]
    log_ratio = new_valid.detach() - old.detach()[mask]
    weight = log_ratio.clamp(max=math.log(max_ratio)).exp()
    return -(weight * advantages.detach()[mask] * new_valid).mean()


def overlong_penalty(lengths, limit, window):
    """计算软长度惩罚。 / Compute a soft length penalty.

    公式与步骤 / Formula & Steps
        到 limit-window 为零，随后线性降至 limit 处的 -1，之后保持 -1。
        Stay at zero through limit-window, fall linearly to -1 at limit, then saturate.

    参数与形状 / Args & Shapes
        lengths: 任意形状的整数张量 / integer tensor of any shape; limit, window: int.

    返回 / Returns
        同形状浮点惩罚。 / Floating penalties matching lengths.

    约束与边界 / Rules & Edge Cases
        仅允许 0 < window <= limit，否则抛出 ValueError。 / Raise ValueError outside this range.

    提示 / Hint
        调用方在分配优势前加到结果分。 / The caller adds penalties to outcomes before computing credit.
    """
    if not 0 < window <= limit:
        raise ValueError("Expected 0 < window <= limit")
    return ((limit - window - lengths) / window).clamp(-1, 0)
