"""5. 广义优势估计与多步回报 / GAE and n-Step Returns

教程 / Tutorial:
    中文: docs/zh/part1-foundations/ch05_nstep_gae.md
    English: docs/en/part1-foundations/ch05_nstep_gae.md

背景 / Overview:
    从同一段 rollout 构造优势与 critic 目标，比较固定步长和多步加权的区别。
    Use one rollout window to compare fixed horizons with the mixture of horizons behind GAE.

验证 / Test:
    POSTTRAINLAB_TARGET=reference bash run-test 5
"""

import torch


@torch.no_grad()
def gae(rewards, values, terminated, gamma, lam):
    """计算广义优势和价值目标。 / Compute generalized advantages and critic targets.

    公式与步骤 / Formula & Steps:
        令 c_t 表示未终止，从 A_T = 0 反向递推。
        Let c_t be 1 on nonterminal transitions and 0 otherwise. Scan backward from A_T = 0:
        delta_t = r_t + gamma c_t V_{t+1} - V_t
        A_t = delta_t + gamma lam c_t A_{t+1}.

    参数与形状 / Args & Shapes:
        - rewards: [B, T] 浮点即时奖励 / floating transition rewards
        - values: [B, T+1] 浮点状态价值，含窗口末值 / floating state values including the boundary
        - terminated: bool [B, T] 仅真实终止转移为真 / true only on transitions into terminal states
        - gamma, lam: float [0, 1] 折扣与迹衰减 / discount and trace decay

    返回 / Returns:
        (advantages, value_targets)：均为不带梯度的 [B, T]，广义 lambda 回报为 V_t + A_t。
        Both are detached [B, T]; the critic uses generalized lambda-return targets V_t + A_t.

    约束与边界 / Rules & Edge Cases:
        终止时排除下一价值和后续 TD 误差；非终止窗口末端仍使用 V_T。
        Termination excludes both the next value and later TD errors. Bootstrap with
        V_T at a nonterminal window end.
        无填充或窗口内限时截断；各行独立，不跨批归一化。
        No padding or mid-window time-limit truncation. Never mix rows or normalize across the batch.

    提示 / Hint:
        令 lam 为零检查一步目标。 / What remains of the one-step target when lam is zero?
    """
    # A terminal transition has no continuation value.
    next_values = values[:, 1:].masked_fill(terminated, 0)
    deltas = rewards + gamma * next_values - values[:, :-1]
    advantages = torch.empty_like(deltas)
    carry = torch.zeros_like(deltas[:, 0])
    for t in reversed(range(rewards.size(1))):
        # Cut the trace too, or TD errors from the next episode leak backward.
        carry = deltas[:, t] + gamma * lam * carry.masked_fill(terminated[:, t], 0)
        advantages[:, t] = carry
    return advantages, advantages + values[:, :-1]


@torch.no_grad()
def n_step_returns(rewards, values, terminated, gamma, n):
    """显式构造多步回报。 / Construct explicit n-step targets.

    公式与步骤 / Formula & Steps:
        从每个 t 起累加至多 n 个折扣奖励，若未终止则在步长或窗口边界自举。
        Sum up to n discounted rewards from each t. After h steps, add gamma^h V_{t+h}
        at the horizon or window end if no terminal transition occurred.

    参数与形状 / Args & Shapes:
        - rewards: [B, T] 浮点奖励 / floating rewards
        - values: [B, T+1] 浮点状态价值 / floating state values
        - terminated: bool [B, T] 真实终止转移 / true terminal transitions
        - gamma: float [0, 1] 折扣 / discount
        - n: int 最大步长 / maximum horizon

    返回 / Returns:
        不带梯度的 [B, T] 价值目标。 / Detached [B, T] value targets.

    约束与边界 / Rules & Edge Cases:
        n < 1 时抛出 ValueError。保留终止奖励但不跨越终止；n 可以超过剩余窗口。
        Raise ValueError for n < 1. Include the terminal reward but never bootstrap
        across it. The horizon may exceed the remaining window.
        与 GAE 相同，各行独立，无填充或窗口内限时截断。
        As for GAE, process rows independently without padding or mid-window time limits.

    提示 / Hint:
        从窗口最后一步开始检查索引。 / Which value follows the last reward in the window?
    """
    if n < 1:
        raise ValueError("n must be positive")
    targets = torch.empty_like(rewards)
    for start in range(rewards.size(1)):
        end = min(start + n, rewards.size(1))
        # Seed the shorter horizon with its own boundary value.
        result = values[:, end]
        for t in reversed(range(start, end)):
            result = rewards[:, t] + gamma * result.masked_fill(terminated[:, t], 0)
        targets[:, start] = result
    return targets
