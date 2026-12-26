"""11. PPO 训练步 / PPO Update Step

Tutorial ZH: ../docs/zh/part2-post-training/ch07_ppo.md
Tutorial EN: ../docs/en/part2-post-training/ch07_ppo.md

概览 / Overview
    用同一批在线采样数据训练策略和价值模型。
    Train the policy and critic on one fixed batch of on-policy responses.

测试 / Test: POSTTRAINLAB_TARGET=exercises bash run-test 11
验证参考解 / Check solution: POSTTRAINLAB_TARGET=reference bash run-test 11
"""
from typing import Callable

import math

import torch
import torch.nn.functional as F
from torch import Generator, Tensor, nn
from torch.optim import Optimizer


def ppo_step(actor: nn.Module, critic: nn.Module, reference: nn.Module, optimizer: Optimizer,
             prompt_ids: Tensor, verify: Callable[[Tensor, Tensor], Tensor], generator: Generator,
             *, max_new_tokens: int, temperature: float = 1., bootstrap_truncated: bool = False,
             epochs: int = 2, beta: float = .1, gamma: float = 1., lam: float = .95,
             clip_eps: float = .2, value_coef: float = .5, entropy_coef: float = .01) -> dict[str, Tensor]:
    """采样一次，在同一整批数据上做 epochs 次 PPO 更新。
    Collect one rollout and perform epochs full-batch PPO updates on it.

    公式与步骤 / Formula & Steps
        1. 无梯度自回归采样 T 步，冻结所选词元的旧对数概率和前缀价值。
           Sample autoregressively without gradients for T steps. Freeze selected
           log-probs at generation time and snapshot prefix values before updating.
        2. 每个有效词元扣除 beta * k1，在末个有效位置加终局评分。
           Use sampled k1 = log p_old - log p_ref. Add the terminal score only
           at the last valid token, on top of the per-token penalty -beta * k1.
        3. 用折扣 gamma 和迹衰减 lam 反向计算 GAE。价值目标用原始优势，策略用白化优势。
           对全批有效词元减均值，除以总体标准差加 1e-8。
           Compute GAE backwards with discount gamma and trace decay lam. Freeze
           targets = old values + raw GAE. Center actor advantages over all valid
           tokens and divide by population std + 1e-8.
        4. 每轮保留完整前缀，批量教师强制回放固定回答；反向传播前清空梯度。
           Each time, teacher-force the fixed prompt and response in one differentiable
           batched forward per trainable model. Preserve full prefixes; never resample
           or backpropagate through generation. Clear gradients before each backward.
        5. 对有效词元取均值，策略和价值共用 clip_eps，熵覆盖整个词表。
           策略取裁剪前后较小的收益，价值损失取裁剪前后较大平方误差的一半。
           Minimize clipped PPO policy loss + value_coef * clipped value loss
           - entropy_coef * full-vocabulary entropy over valid tokens. Take the smaller
           of clipped and unclipped policy gains. Use clip_eps
           around ratio 1 and around old values; take half the larger of the
           unclipped and clipped squared value errors.

    参数与形状 / Args & Shapes
        prompt_ids [B,P]：等长、非空、无填充。Equal-length nonempty unpadded prompts.
        因果模型 / Causal outputs: actor and frozen reference logits [B,L,V],
        critic prefix values [B,L,1]. optimizer 同时更新 / owns actor and critic.
        T = max_new_tokens. 每步每行抽一个词元，结束后也继续抽样。
        Draw once per row per step even after EOS with
        torch.multinomial(probs, 1, generator=generator).
        仅调用一次 / Call verify(ids, mask) once for scores [B].

    返回 / Returns
        脱离计算图的字典 / Dict of detached tensors:
        [B,T] ids (仅回答 / responses only), mask (bool), old_log_probs, rewards,
        advantages (白化 / whitened), targets; [epochs] losses (每步更新前 / pre-step).
        除 ids 外，填充处清零。Zero masked rollout entries except ids.

    约束与边界 / Rules & Edge Cases
        独立实现，不导入前题答案。Implement from scratch without earlier solutions.
        保留首个 EOS (0)，屏蔽后续词元；默认到达上限即终止，终止时自举值为零。
        Include the first EOS (0), mask later draws. By default the horizon is
        terminal. All terminals, including EOS at the horizon, bootstrap from zero.
        若 bootstrap_truncated=True 且无 EOS，忽略评分，用最后一个词元之后的冻结价值自举。
        Only with bootstrap_truncated=True and no EOS, ignore the score and
        bootstrap from the frozen critic AFTER the final token.
        采样和回放时策略与参考 logits 均除以 temperature；关闭 dropout。
        Divide both policies' logits by temperature for sampling and replay.
        即使模型输出 fp16/bf16，概率、评分和损失也用 float32。
        Assume deterministic forwards (dropout off). Compute probabilities,
        scores and losses in float32 even for fp16/bf16 outputs.
        以下情况抛出 ValueError / Raise ValueError for max_new_tokens < 1,
        epochs < 1, or nonfinite/nonpositive temperature. 更新前拒绝非有限的有效评分。
        Raise ValueError before updating for any nonfinite score actually used.

    提示 / Hint
        位置 P-1+t 预测回答词元 t。Position P-1+t predicts response token t.
        单个有效词元的白化优势为零。A singleton has zero whitened advantage.
    """
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Expected positive finite temperature")
    if epochs < 1 or max_new_tokens < 1:
        raise ValueError("Expected positive epochs and horizon")

    # Position P-1 predicts the first response token and values its prefix.
    start = prompt_ids.size(1) - 1

    def selected(logits):
        logits = logits.masked_fill(~mask[..., None], 0)
        return logits.log_softmax(-1).gather(-1, ids[..., None]).squeeze(-1).masked_fill(~mask, 0)

    with torch.no_grad():
        seq = prompt_ids
        sampled_logp = []
        for _ in range(max_new_tokens):
            logits = actor(seq)[:, -1].float() / temperature
            probs = logits.softmax(-1)
            token = torch.multinomial(probs, 1, generator=generator)
            sampled_logp.append(logits.log_softmax(-1).gather(1, token))
            seq = torch.cat((seq, token), dim=1)
        ids = seq[:, start + 1:]
        mask = F.pad(ids[:, :-1].eq(0).cumsum(1), (1, 0)).eq(0)
        inputs = seq[:, :-1]
        old = torch.cat(sampled_logp, dim=1).reshape_as(ids).masked_fill(~mask, 0)
        ref = selected(reference(inputs)[:, start:].float() / temperature)
        snapshot = critic(seq)[:, start:, 0].float()
        values = snapshot[:, :-1].masked_fill(~mask, 0)
        truncated = ~ids.eq(0).any(1) & bootstrap_truncated
        scores = verify(ids, mask).float().masked_fill(truncated, 0)
        if not torch.isfinite(scores).all():
            raise ValueError("Nonfinite verifier score")
        rewards = -beta * (old - ref)
        rewards.scatter_add_(1, mask.sum(1, keepdim=True) - 1, scores[:, None])

        raw = torch.zeros_like(values)
        # Only unfinished rows carry the post-token value into the final GAE residual.
        next_value = snapshot[:, -1].masked_fill(~truncated, 0)
        trace = 0.
        for t in reversed(range(max_new_tokens)):
            delta = rewards[:, t] + gamma * next_value - values[:, t]
            trace = delta + gamma * lam * trace
            raw[:, t] = trace
            next_value = values[:, t]
        # Whitening changes units, so form value targets before scaling actor credit.
        targets = values + raw
        std, mean = torch.std_mean(raw[mask], correction=0)
        advantages = ((raw - mean) / (std + 1e-8)).masked_fill(~mask, 0)

    losses = []
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        logits = actor(inputs)[:, start:].float() / temperature
        ratio = (selected(logits)[mask] - old[mask]).exp()
        credit = advantages[mask]
        policy = -torch.minimum(ratio * credit, ratio.clamp(1-clip_eps, 1+clip_eps) * credit).mean()
        current = critic(inputs)[:, start:, 0].float()[mask]
        clipped = values[mask] + (current - values[mask]).clamp(-clip_eps, clip_eps)
        value = .5 * torch.maximum((current - targets[mask]).square(),
                                   (clipped - targets[mask]).square()).mean()
        logp = logits[mask].log_softmax(-1)
        entropy = -(logp.exp() * logp.masked_fill(logp.isneginf(), 0)).sum(-1).mean()
        loss = policy + value_coef * value - entropy_coef * entropy
        losses.append(loss.detach())
        loss.backward()
        optimizer.step()
    return dict(ids=ids, mask=mask, old_log_probs=old, rewards=rewards,
                advantages=advantages, targets=targets, losses=torch.stack(losses))
