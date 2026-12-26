"""18. REINFORCE++ 训练步 / REINFORCE++ Update Step

Tutorial ZH: ../docs/zh/part2-post-training/ch09_grpo.md
Tutorial EN: ../docs/en/part2-post-training/ch09_grpo.md

概览 / Overview
    用未来奖励之和为每个词元分配不同的优势。
    Assign token-specific advantages using cumulative future rewards.

测试 / Test: POSTTRAINLAB_TARGET=exercises bash run-test 18
"""

import math

import torch


def reinforce_pp_step(actor, reference, optimizer, prompt_ids, verify, generator, *,
              group_size, max_new_tokens, temperature=1., epochs=2, clip_eps=.2, beta=.1):
    """采样一次，固定回答，每轮做一次 REINFORCE++ 更新。
    Collect one rollout and take one REINFORCE++ optimizer step per epoch on the same responses.

    公式与步骤 / Formula & Steps
        1. 按提示顺序连续复制每行 G 次，无梯度自回归采样 T 步，冻结生成时的对数概率。
           Repeat each prompt G times in prompt-major order. Sample autoregressively
           without gradients for T steps. Freeze selected old log-probs at generation
           time, before any updates. 每步每行抽一次，结束后也继续抽样。
           Draw once per row per step, even after EOS, using
           torch.multinomial(probs, 1, generator=generator).
        2. 保留首个 EOS (0)，屏蔽后续词元。评分一次，冻结采样统计量。
           Include the first EOS (0), mask later draws. Score once and freeze
           rollout statistics. 逐词元扣除 beta * k1，在末个有效词元加评分。
           对全批有效词元的无折扣回报减均值，除以总体标准差加 1e-6。
           Apply -beta * k1 per token with sampled k1 = log p_old - log p_ref.
           Add the score at the last valid token. Sum rewards from each token to
           the end without discounting. Center returns across all valid tokens
           and divide by population std + 1e-6.
        3. 每次更新用完整前缀批量教师强制回放，位置 P-1+t 预测回答词元 t。
           For each step, teacher-force the fixed prompt and response in one
           differentiable batched actor forward. Preserve full prefixes: position
           P-1+t predicts response token t. 不重采样，梯度不经过生成过程。
           Do not resample or backpropagate through generation.
        4. 逐词元最小化 PPO 裁剪收益的负值。Minimize negative clipped PPO gain
           per token: -min(r*A, clip(r, 1-clip_eps, 1+clip_eps)*A), where A is
           the advantage and r = exp(current log-prob - old log-prob).
           先平均回答内有效词元，再平均回答。Average valid tokens within each
           response, then average across responses.
           每次反向传播前清空梯度。Clear gradients before each backward.

    参数与形状 / Args & Shapes
        prompt_ids [B,P]：无填充提示 / unpadded prompts.
        G = group_size (>= 1), T = max_new_tokens. generator：采样随机源 / sampling RNG.
        actor, reference (冻结 / frozen):
        因果模型输出 / causal model outputs: logits [B*G,L,V].
        optimizer 只更新 actor。The optimizer updates only the actor.
        仅调用一次 / Call verify(ids, mask) once on responses [B,G,T]
        for detached float32 scores [B,G] (评分不带梯度).

    返回 / Returns
        脱离计算图的字典 / Dict of detached tensors:
        ids (仅回答 / responses only), mask (bool), old_log_probs, advantages:
        [B,G,T]. 除 ids 外，屏蔽处清零。Zero masked entries except ids.
        loss：只返回最后一次更新前的标量，不返回损失向量。
        Return only the final pre-step scalar loss, not a vector of shape [epochs].

    约束与边界 / Rules & Edge Cases
        独立实现，不导入其他练习。Implement without importing other exercises.
        关闭 dropout；即使模型输出 fp16/bf16，概率、评分和损失也用 float32。
        Assume deterministic forwards (dropout off). Compute probabilities,
        scores and losses in float32 even for fp16/bf16 outputs.
        采样与回放时 logits 均除以 temperature，参考模型同温度。
        Divide logits by temperature for sampling and replay (reference too).
        采样前检查参数，以下情况抛出 ValueError：
        Before sampling raise ValueError for group_size < 1, max_new_tokens < 1,
        epochs < 1, or nonfinite/nonpositive temperature.
        更新前拒绝非有限评分。Raise ValueError before updating for nonfinite scores.

    提示 / Hint
        G=1 仍可跨词元白化。Whitening across tokens works even with one response per prompt.
    """
    raise NotImplementedError("TODO 18: reinforce_pp_step")
