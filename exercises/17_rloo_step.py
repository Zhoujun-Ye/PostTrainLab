"""17. RLOO 训练步 / RLOO Update Step

Tutorial ZH: ../docs/zh/part2-post-training/ch09_grpo.md
Tutorial EN: ../docs/en/part2-post-training/ch09_grpo.md

概览 / Overview
    用同组其他回答的平均分衡量每个回答的表现。
    Evaluate each response against the mean score of its peers.

测试 / Test: POSTTRAINLAB_TARGET=exercises bash run-test 17
"""

import math

import torch


def rloo_step(actor, optimizer, prompt_ids, verify, generator, *,
              group_size, max_new_tokens, temperature=1.):
    """在线采样一次，只做一次 RLOO 更新。Collect one on-policy batch and take exactly one RLOO step.

    公式与步骤 / Formula & Steps
        1. 按提示顺序连续复制每行 G 次，无梯度自回归采样 T 步，冻结生成时的对数概率。
           Repeat each prompt G times in prompt-major order. Sample autoregressively
           without gradients for T steps. Freeze selected old log-probs at generation
           time, before any updates. 每步每行抽一次，结束后也继续抽样。
           Draw once per row per step, even after EOS, using
           torch.multinomial(probs, 1, generator=generator).
        2. 保留首个 EOS (0)，屏蔽后续词元。评分一次，冻结采样统计量。
           Include the first EOS (0), mask later draws. Score once and freeze
           rollout statistics. 每个评分减去同组其他 G-1 个评分的均值，将优势广播给有效词元。
           Subtract the mean score of the other G-1 responses from each score.
           Broadcast this fixed response advantage over its valid tokens.
        3. 每次更新用完整前缀批量教师强制回放，位置 P-1+t 预测回答词元 t。
           For each step, teacher-force the fixed prompt and response in one
           differentiable batched actor forward. Preserve full prefixes: position
           P-1+t predicts response token t. 不重采样，梯度不经过生成过程。
           Do not resample or backpropagate through generation.
        4. 最小化优势乘序列对数概率的负均值，不裁剪。
           Minimize the negative mean over B*G responses of advantage times
           summed valid token log-probability, without clipping.
           每次反向传播前清空梯度。Clear gradients before each backward.

    参数与形状 / Args & Shapes
        prompt_ids [B,P]：无填充提示 / unpadded prompts.
        G = group_size (>= 2), T = max_new_tokens. generator：采样随机源 / sampling RNG.
        actor:
        因果模型输出 / causal model outputs: logits [B*G,L,V].
        optimizer 只更新 actor。The optimizer updates only the actor.
        仅调用一次 / Call verify(ids, mask) once on responses [B,G,T]
        for detached float32 scores [B,G] (评分不带梯度).

    返回 / Returns
        脱离计算图的字典 / Dict of detached tensors:
        ids (仅回答 / responses only), mask (bool), old_log_probs, advantages:
        [B,G,T]. 除 ids 外，屏蔽处清零。Zero masked entries except ids.
        loss：更新前的标量损失。Scalar loss before the optimizer step.

    约束与边界 / Rules & Edge Cases
        独立实现，不导入其他练习。Implement without importing other exercises.
        关闭 dropout；即使模型输出 fp16/bf16，概率、评分和损失也用 float32。
        Assume deterministic forwards (dropout off). Compute probabilities,
        scores and losses in float32 even for fp16/bf16 outputs.
        采样与回放时 logits 均除以 temperature。
        Divide logits by temperature for sampling and replay.
        采样前检查参数，以下情况抛出 ValueError：
        Before sampling raise ValueError for group_size < 2, max_new_tokens < 1,
        or nonfinite/nonpositive temperature.
        更新前拒绝非有限评分。Raise ValueError before updating for nonfinite scores.

    提示 / Hint
        不要按回答长度归一化。Use a sequence sum, not a length-normalized score.
    """
    raise NotImplementedError("TODO 17: rloo_step")
