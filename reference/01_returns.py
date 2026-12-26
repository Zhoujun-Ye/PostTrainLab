"""1. 折扣回报 / Discounted Returns

教程 / Tutorial:
    中文: docs/zh/part1-foundations/ch03_policy_gradient_baselines.md
    English: docs/en/part1-foundations/ch03_policy_gradient_baselines.md

背景 / Overview:
    在批量 rollout 中，真正终止和采样窗口结束对未来奖励的处理不同。
    A terminal transition ends a return, but a rollout boundary can leave future rewards unseen.

验证 / Test:
    POSTTRAINLAB_TARGET=reference bash run-test 1
"""

import torch


@torch.no_grad()
def discounted_returns(rewards, terminated, bootstrap, gamma):
    """计算每一步的剩余回报。 / Compute discounted reward-to-go at each step.

    公式与步骤 / Formula & Steps:
        从窗口末端向前递推，G_T 为 bootstrap。
        Work backward from G_T = bootstrap:
        G_t = r_t + gamma * G_{t+1}（未终止 / nonterminal）；否则 / otherwise G_t = r_t.

    参数与形状 / Args & Shapes:
        - rewards: [B, T] 浮点即时奖励 / floating transition rewards
        - terminated: bool [B, T] 真实终止标记 / true terminal transitions
        - bootstrap: [B] 浮点窗口末值 / floating values at the window boundary
        - gamma: float 折扣因子 / discount factor

    返回 / Returns:
        [B, T] 各行独立的回报，不带梯度。 / Detached returns, one trajectory per row.

    约束与边界 / Rules & Edge Cases:
        无填充。终止步保留当前奖励，但不使用后续奖励或末值；未终止的窗口末端仍需自举。
        No padding. Keep the terminal reward but exclude all later rewards and bootstrap.
        Use the boundary value when the window ends without termination.

    提示 / Hint:
        同一列中，哪些行还能延续？ / Which rows can still carry future value at this column?
    """
    returns = torch.empty_like(rewards)
    carry = bootstrap
    for t in reversed(range(rewards.size(1))):
        # Reset only the future term; the terminal reward still belongs to this step.
        carry = rewards[:, t] + gamma * carry.masked_fill(terminated[:, t], 0)
        returns[:, t] = carry
    return returns
