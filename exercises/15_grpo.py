"""15. 无价值模型的策略梯度 / Critic-Free Policy Gradients

Tutorial ZH: ../docs/zh/part2-post-training/ch09_grpo.md
Tutorial EN: ../docs/en/part2-post-training/ch09_grpo.md

概览 / Overview
    对比 GRPO、RLOO 和 REINFORCE++ 的基线与损失归约方式。
    Compare baselines and loss reductions in GRPO, RLOO and REINFORCE++.

测试 / Test: POSTTRAINLAB_TARGET=exercises bash run-test 15
"""
import torch
from torch import Tensor


def group_advantages(rewards: Tensor, std_eps: float = 1e-6) -> Tensor:
    """计算 GRPO 组内优势。Compute within-group GRPO advantages.

    公式与步骤 / Formula & Steps
        每行减去组均值，再除以总体标准差加 std_eps。
        Center each row and divide by its population standard deviation + std_eps.

    参数与形状 / Args & Shapes
        rewards [B,G]：每个提示有 G 个回答。G response rewards per prompt.
        std_eps：分母稳定项。Additive denominator stabilizer.

    返回 / Returns
        不带梯度的标准化奖励。Detached standardized rewards [B,G].

    约束与边界 / Rules & Edge Cases
        同分组或单元素组必须得到有限的精确零。
        Tied or singleton groups must produce finite, exact zeros.

    提示 / Hint
        不同提示不共享统计量。Keep statistics separate for each prompt.
    """
    raise NotImplementedError("TODO 15: group_advantages")


def grpo_loss(new_log_probs: Tensor, old_log_probs: Tensor, response_mask: Tensor, advantages: Tensor,
              clip_eps: float) -> Tensor:
    """计算 GRPO 逐词元裁剪损失。Compute the clipped GRPO actor loss.

    公式与步骤 / Formula & Steps
        逐有效词元取较小收益。For each valid token use the pessimistic PPO gain:
        r = exp(new - old), gain = min(r*A, clip(r, 1-clip_eps, 1+clip_eps)*A).
        取负收益，不另加 KL。Use negative gain without a separate KL term.
        先在每个回答内平均有效词元，再平均回答。Average valid tokens within
        each response, then average across responses.

    参数与形状 / Args & Shapes
        new_log_probs, old_log_probs, response_mask (bool): [B,G,T].
        advantages (A): [B,G]，广播到词元 / broadcast over tokens.
        clip_eps：裁剪半径 / clipping radius.

    返回 / Returns
        标量损失。Scalar actor loss.

    约束与边界 / Rules & Edge Cases
        每个回答至少一个有效词元；仅 new_log_probs 接收梯度。
        Every response has at least one valid token. Only new_log_probs receives
        gradients. 掩码外非有限值不得影响结果或梯度。Masked NaN or Inf must
        not affect loss or gradients.

    提示 / Hint
        长短回答等权。Short and long responses carry equal weight.
    """
    raise NotImplementedError("TODO 15: grpo_loss")


def rloo_advantages(rewards: Tensor) -> Tensor:
    """计算留一法优势。Compute leave-one-out advantages.

    公式与步骤 / Formula & Steps
        每个奖励减去同组其余 G-1 个奖励的均值。
        Subtract the mean reward of the other G-1 responses from each reward.

    参数与形状 / Args & Shapes
        rewards [B,G]：一行对应一个提示。Each row is one prompt group.

    返回 / Returns
        不带梯度的回答优势。Detached response advantages [B,G].

    约束与边界 / Rules & Edge Cases
        G < 2 时抛出 ValueError，不除以标准差。
        Raise ValueError for G < 2. Do not divide by a standard deviation.

    提示 / Hint
        G=2 时两个优势互为相反数。For G=2 the advantages have opposite signs or are both zero.
    """
    raise NotImplementedError("TODO 15: rloo_advantages")


def rloo_loss(log_probs: Tensor, response_mask: Tensor, advantages: Tensor) -> Tensor:
    """计算在线序列策略梯度损失。Compute the on-policy sequence loss.

    公式与步骤 / Formula & Steps
        对每个回答的有效词元对数概率求和，乘固定优势，再对回答取负均值。
        Sum valid token log-probs per response, multiply by its fixed advantage,
        then take the negative mean over responses.

    参数与形状 / Args & Shapes
        log_probs, response_mask (bool): [B,G,T]. advantages: [B,G].
        每个回答一个优势。One advantage per response.

    返回 / Returns
        标量损失。Scalar policy-gradient loss.

    约束与边界 / Rules & Edge Cases
        不用概率比或裁剪；仅有效 log_probs 接收梯度，忽略被屏蔽的非有限值。
        No ratio or clipping. Only valid log_probs receive gradients.
        Ignore masked values even when nonfinite.

    提示 / Hint
        序列概率是条件概率的乘积。A sequence probability is a product, so its log is a sum.
    """
    raise NotImplementedError("TODO 15: rloo_loss")


def reinforce_plus_plus_advantages(token_rewards: Tensor, response_mask: Tensor,
                                  std_eps: float = 1e-6) -> Tensor:
    """将塑形奖励转为逐词元优势。Convert shaped rewards into token advantages.

    公式与步骤 / Formula & Steps
        每个位置累加本回答从当前到末尾的有效奖励，不打折。
        Compute undiscounted reward-to-go within each response, including the
        current token. 忽略掩码外奖励。Ignore masked rewards, even NaN or Inf.
        对全批有效回报统一标准化。Center all valid returns together and divide
        by their population std + std_eps (总体标准差加稳定项).

    参数与形状 / Args & Shapes
        token_rewards, response_mask (bool): [B,G,T]. 每个回答至少一个有效词元。
        Each response has at least one valid token. std_eps stabilizes the denominator.

    返回 / Returns
        不带梯度的逐词元优势。Detached token advantages [B,G,T].

    约束与边界 / Rules & Edge Cases
        不按组中心化，允许 G=1；掩码外及有效回报恒定时返回精确零。
        No group centering; G may be 1. Return exact zeros at masked positions
        and for constant valid returns.

    提示 / Hint
        若沿用第 10 题，先合并 B 和 G，逐词元扣 k1 并在末个有效位置加分，再恢复形状。
        For exercise 10 shaping, flatten B and G, apply a per-token k1 penalty
        and add the score at the last valid token, then restore the original shape.
    """
    raise NotImplementedError("TODO 15: reinforce_plus_plus_advantages")


def reinforce_plus_plus_loss(new_log_probs: Tensor, old_log_probs: Tensor, response_mask: Tensor,
                             advantages: Tensor, clip_eps: float) -> Tensor:
    """用逐词元优势计算 REINFORCE++ 损失。Apply GRPO clipping with token-specific credit.

    公式与步骤 / Formula & Steps
        逐有效词元取较小收益。For each valid token use the pessimistic PPO gain:
        r = exp(new - old), gain = min(r*A, clip(r, 1-clip_eps, 1+clip_eps)*A).
        取负收益，不另加 KL。Use negative gain without a separate KL term.
        先在每个回答内平均有效词元，再平均回答。Average valid tokens within
        each response, then average across responses.

    参数与形状 / Args & Shapes
        new_log_probs, old_log_probs, response_mask (bool): [B,G,T].
        advantages (A): [B,G,T]，逐词元 / per token.
        clip_eps：裁剪半径 / clipping radius.

    返回 / Returns
        标量损失。Scalar actor loss.

    约束与边界 / Rules & Edge Cases
        每个回答至少一个有效词元；仅 new_log_probs 接收梯度。
        Every response has at least one valid token. Only new_log_probs receives
        gradients. 掩码外非有限值不得影响结果或梯度。Masked NaN or Inf must
        not affect loss or gradients.

    提示 / Hint
        同一回答内优势可变号。Advantages can change sign within a response.
    """
    raise NotImplementedError("TODO 15: reinforce_plus_plus_loss")



def reinforce_plus_plus_baseline_advantages(rewards: Tensor, std_eps: float = 1e-6) -> Tensor:
    """计算 REINFORCE++-Baseline 回答优势。Compute response-level baseline advantages.

    公式与步骤 / Formula & Steps
        按提示减去组均值，再对全部 B*G 个中心化奖励统一标准化。
        Center rewards per prompt, then standardize all B*G centered rewards
        together using population std + std_eps (总体标准差加稳定项).

    参数与形状 / Args & Shapes
        rewards [B,G]：每行一组回答奖励。One response group per row.
        std_eps：分母稳定项。Additive denominator stabilizer.

    返回 / Returns
        供下一损失使用的冻结优势。Detached advantages [B,G] for the loss below.

    约束与边界 / Rules & Edge Cases
        G < 2 时抛出 ValueError。Raise ValueError for G < 2.

    提示 / Hint
        各组均值不同，但共享尺度。Group means may differ, but all groups share a scale.
    """
    raise NotImplementedError("TODO 15: reinforce_plus_plus_baseline_advantages")


def reinforce_plus_plus_baseline_loss(new_log_probs: Tensor, old_log_probs: Tensor,
                                      ref_log_probs: Tensor, response_mask: Tensor,
                                      advantages: Tensor, clip_eps: float, beta: float) -> Tensor:
    """计算带独立 k2 惩罚的基线损失。Compute the baseline loss with separate k2 (Eq. 8).

    公式与步骤 / Formula & Steps
        逐有效词元取较小收益。For each valid token use the pessimistic PPO gain:
        r = exp(new - old), gain = min(r*A, clip(r, 1-clip_eps, 1+clip_eps)*A).
        损失为负收益加独立惩罚，不做 KL 奖励塑形。
        Use -gain + beta * 0.5 * (new - ref)^2, not a KL-shaped reward.
        先在每个回答内平均有效词元，再平均回答。Average valid tokens within
        each response, then average across responses.

    参数与形状 / Args & Shapes
        new_log_probs, old_log_probs, ref_log_probs, response_mask (bool): [B,G,T].
        advantages (A): [B,G]，广播到词元 / broadcast over tokens.
        clip_eps：裁剪半径 / clipping radius. beta：惩罚系数 / penalty weight.

    返回 / Returns
        标量损失。Scalar actor loss.

    约束与边界 / Rules & Edge Cases
        每个回答至少一个有效词元；仅 new_log_probs 接收梯度。
        Every response has at least one valid token. Only new_log_probs receives
        gradients. 掩码外非有限值不得影响结果或梯度。Masked NaN or Inf must
        not affect loss or gradients.

    提示 / Hint
        参考策略和旧策略作用不同。The reference anchors k2; the old policy anchors the ratio.
    """
    raise NotImplementedError("TODO 15: reinforce_plus_plus_baseline_loss")
