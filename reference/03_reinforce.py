"""3. 策略梯度与基线 / REINFORCE and Baselines

教程 / Tutorial:
    中文: docs/zh/part1-foundations/ch03_policy_gradient_baselines.md
    English: docs/en/part1-foundations/ch03_policy_gradient_baselines.md

背景 / Overview:
    用终局奖励构造 Monte Carlo 策略梯度，再比较基线对方差和偏差的影响。
    Build a Monte Carlo policy gradient from terminal rewards, then compare how baselines affect variance and bias.

验证 / Test:
    POSTTRAINLAB_TARGET=reference bash run-test 3
"""

import torch


def reinforce_loss(log_probs, response_mask, rewards, baseline=0.0):
    """构造按回答平均的损失。 / Form a response-averaged REINFORCE loss.

    公式与步骤 / Formula & Steps:
        每条回答先累加有效 token 的对数概率，再按优势加权。
        Sum valid log-probabilities within each response, then weight by its advantage:
        L = -mean_b[(R_b - baseline) * sum_valid_t log_probs[b,t]].

    参数与形状 / Args & Shapes:
        - log_probs: [B, T] 已与采样 token 对齐的浮点对数概率 / token-aligned floating log-probabilities
        - response_mask: bool [B, T] 有效回答位置 / valid response positions
        - rewards: [B] 每行一个固定浮点终奖 / one fixed floating terminal reward per row
        - baseline: float 外部常数，默认 0.0 / external scalar, default 0.0

    返回 / Returns:
        待最小化的可微标量，梯度只传给有效的 log_probs。
        Differentiable scalar to minimize; only valid log_probs receive gradients.

    约束与边界 / Rules & Edge Cases:
        每行至少一个有效 token。回答等权，不按长度归一化，不从本批估计基线。
        Each row has at least one valid token. Ignore other positions, weight responses
        equally, never divide by response length and never fit the baseline on this batch.

    提示 / Hint:
        想想同一回答中两个动作共享什么信号。 / What signal do two actions in one response share?
    """
    sequence_log_probs = log_probs.masked_fill(~response_mask, 0).sum(dim=-1)
    # Rewards weight the policy gradient, not a second gradient path.
    advantages = rewards.detach() - baseline
    return -(sequence_log_probs * advantages).mean()


@torch.no_grad()
def optimal_baseline(rewards, scores):
    """估计最优常数基线。 / Fit a second-moment minimizing constant baseline.

    公式与步骤 / Formula & Steps:
        选择 b，使梯度估计的经验二阶矩最小。
        Choose b to minimize the empirical second moment mean_i ||(R_i - b) score_i||².

    参数与形状 / Args & Shapes:
        - rewards: [N] 浮点样本奖励 / floating sample rewards
        - scores: [N, D] 浮点策略得分向量 / floating score vectors grad log pi

    返回 / Returns:
        不带梯度的标量基线。 / Detached scalar baseline.

    约束与边界 / Rules & Edge Cases:
        所有得分向量为零时返回零。此结果仅供诊断，对拟合样本并非独立基线。
        Return zero if all scores vanish. This diagnostic is not an independent
        baseline for the samples used to fit it.

    提示 / Hint:
        对 b 求导时，哪些样本权重更大？ / When differentiating in b, which samples weigh more?
    """
    # Squaring the vector norm gives each sample its second-moment weight.
    weights = scores.square().sum(-1)
    if not weights.any():
        return rewards.new_zeros(())
    return (weights * rewards).sum() / weights.sum()


@torch.no_grad()
def centered_gradients(rewards, scores):
    """比较含自身与留一法的梯度。 / Compare inclusive and leave-one-out (LOO) gradients.

    公式与步骤 / Formula & Steps:
        分别用全部奖励均值和排除样本 i 的均值作为 b_i。
        Use the full mean, then the mean excluding i, in mean_i[(R_i - b_i) score_i].

    参数与形状 / Args & Shapes:
        - rewards: [N] 同一提示下独立同分布的浮点奖励 / i.i.d. floating rewards for one prompt
        - scores: [N, D] 对应的浮点得分向量 / matching floating grad log pi vectors

    返回 / Returns:
        (inclusive, loo)：两个不带梯度的 [D] 平均上升向量。
        Two detached [D] mean ascent vectors, inclusive first, LOO second.

    约束与边界 / Rules & Edge Cases:
        N < 2 时抛出 ValueError。 / Raise ValueError for N < 2.

    提示 / Hint:
        比较两者的尺度，观察自身奖励引入的偏差。
        Compare the scales to see the bias caused by including one's own reward.
    """
    n = rewards.numel()
    if n < 2:
        raise ValueError("Leave-one-out needs at least two samples")
    centered = rewards - rewards.mean()
    inclusive = (centered[:, None] * scores).mean(0)
    # Removing one sample rescales each centered reward by the same factor.
    return inclusive, inclusive * (n / (n - 1))
