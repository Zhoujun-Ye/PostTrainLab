"""37. 轮次边界与价值估计 / Turn Boundaries and Value Estimates

Tutorial ZH: [第 24 章](../docs/zh/part3-agentic-rl/ch24_agentic_vapo_vineppo.md)
Tutorial EN: [Chapter 24](../docs/en/part3-agentic-rl/ch24_agentic_vapo_vineppo.md)

概览 / Overview
区分自举和递推的边界，再比较前缀采样估值与解耦的策略、价值目标。
Separate bootstrap and trace boundaries, then compare sampled prefix values and decoupled targets.

测试 / Test
    POSTTRAINLAB_TARGET=exercises bash run-test 37
    POSTTRAINLAB_TARGET=reference bash run-test 37
"""

import torch


@torch.no_grad()
def turn_gae(rewards, values, next_values, terminated, truncated, gamma, lam):
    """在可能跨回合的窗口中计算逐轮 GAE。 / Compute turn GAE across possible episode resets.

    公式与步骤 / Formula & Steps:
        先算一步残差，再逆序递推。 / Compute one-step residuals and recurse backward:
        delta_t = reward_t + gamma * next_value_t * (1 - terminated_t) - value_t.
        A_t = delta_t + gamma * lam * A_(t+1) unless a boundary stops the trace.

    参数与形状 / Args & Shapes:
        奖励、当前价值、重置前真实下一观测的价值及两个布尔标志均为 [B,T]。
        rewards, values, next_values and bool terminated, truncated: [B,T] without padding.
        next_values scores the actual next observation before reset. gamma and lam are scalars.

    返回 / Returns:
        返回脱离计算图的优势与 lambda 回报目标。 / Detached (advantages, advantages + values),
        both [B,T].

    约束与边界 / Rules & Edge Cases:
        终止同时关闭自举和递推。仅截断时保留自举但切断递推。窗口末尾没有后续残差。
        Termination blocks bootstrap and recursion. Time-limit truncation alone stops recursion
        but preserves bootstrap. At window end use only the one-step residual with its usual bootstrap.

    提示 / Hint:
        重置后的奖励不能传回上一回合。 / Rewards after a reset must not enter the previous episode.
    """
    deltas = rewards + gamma * next_values.masked_fill(terminated, 0) - values
    # Truncation keeps the bootstrap above but cuts the trace below.
    resets = terminated | truncated
    advantages = torch.empty_like(deltas)
    carry = torch.zeros_like(deltas[:, 0])
    for t in reversed(range(deltas.size(1))):
        carry = deltas[:, t] + gamma * lam * carry.masked_fill(resets[:, t], 0)
        advantages[:, t] = carry
    return advantages, advantages + values


@torch.no_grad()
def vine_prefix_values(returns, mask):
    """用 VinePPO 式续写估计前缀价值。 / Estimate prefix values from VinePPO-style continuations.

    公式与步骤 / Formula & Steps:
        对每个前缀的有效续写回报求均值。 / Average valid continuation returns per prefix.

    参数与形状 / Args & Shapes:
        returns 和布尔 mask 为 [B,S]。 / returns and bool mask [B,S]: B prefixes, up to S branches each.

    返回 / Returns:
        脱离计算图的前缀价值。 / Detached prefix values [B].

    约束与边界 / Rules & Edge Cases:
        每行至少有一个有效分支，同一前缀下策略与预算相同。
        Each row has a valid branch. Assume the same continuation policy and budget within a row.

    提示 / Hint:
        无需树搜索，分母只数有效分支。 / No tree search; count only valid branches.
    """
    return returns.masked_fill(~mask, 0).sum(-1) / mask.sum(-1)


def split_actor_critic_targets(rewards, values, next_values, terminated, truncated, gamma, actor_lam):
    """分离策略优势和价值目标的 lambda。 / Decouple actor and critic trace parameters.

    公式与步骤 / Formula & Steps:
        策略优势用 actor_lam，价值目标用 lambda=1 的优势加当前价值。
        Use GAE(actor_lam) for actor advantages and values + GAE(1) for critic targets.

    参数与形状 / Args & Shapes:
        沿用 turn_gae 的无填充输入，actor_lam 和 gamma 为标量。
        As in turn_gae: rewards, values, pre-reset next_values and bool terminated, truncated
        [B,T] without padding; scalar gamma and actor_lam.

    返回 / Returns:
        两个脱离计算图的 [B,T] 张量。 / Detached (actor advantages, critic targets), each [B,T].

    约束与边界 / Rules & Edge Cases:
        两路沿用相同边界：终止禁用自举，终止或截断均切断递推，窗口末尾无后续残差。
        Both follow turn_gae: only termination blocks bootstrap, either flag stops recursion,
        and no residual follows the window.

    提示 / Hint:
        只借鉴 VAPO 的目标拆分，由调用者指定 lambda，不做自适应。
        This VAPO-inspired split uses the caller's lambda, not an adaptive schedule.
    """
    inputs = (rewards, values, next_values, terminated, truncated, gamma)
    actor_advantages, _ = turn_gae(*inputs, lam=actor_lam)
    # The critic uses the full trace regardless of the actor's lambda.
    _, critic_targets = turn_gae(*inputs, lam=1.)
    return actor_advantages, critic_targets
