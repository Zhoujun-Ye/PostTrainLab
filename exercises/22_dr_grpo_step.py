"""22. Dr. GRPO 固定分母更新 / Dr. GRPO with a Fixed Denominator

Tutorial ZH: [第 10 章](../docs/zh/part2-post-training/ch10_dapo_drgrpo.md)
Tutorial EN: [Chapter 10](../docs/en/part2-post-training/ch10_dapo_drgrpo.md)

概览：组内奖励只减均值，损失按预算长度归一化。
Overview: Center rewards without rescaling and normalize by the token budget.
独立实现，不导入其他练习。 / Standalone: do not import other exercises.

测试 / Test: POSTTRAINLAB_TARGET=exercises bash run-test 22
"""

import torch
import torch.nn.functional as F


def dr_grpo_step(actor, optimizer, prompt_ids, verify, generator, *,
              group_size, max_new_tokens, temperature=1., epochs=2, clip_eps=.2):
    """采样后用固定回答训练 Dr. GRPO。 / Train Dr. GRPO on a fixed rollout batch.

    公式与步骤 / Formula & Steps
        1. 每条提示连续复制 G 次，无梯度自回归采样 T 步。所有行都抽样，包括已结束的行。
           Repeat each prompt G times in prompt-major order. Draw autoregressively without
           gradients for T steps, even on finished rows, using
           torch.multinomial(probs, 1, generator=generator).
           保留首个 EOS 0，屏蔽后续抽样。 / Include the first EOS 0; mask later draws.
        2. 每批只调用一次验证器。 / Call verify(ids, mask) once per batch on responses [B,G,T].
           组内只减均值。 / Center without scaling: A = score - group mean.
           将回答优势广播到有效词元。 / Broadcast each response advantage to its valid tokens.
        3. 每轮用完整提示和固定回答做一次可微批量前向，位置 P-1+t 预测回答词元 t。
           Each epoch, teacher-force the fixed prompt + response in one differentiable
           batched forward. Preserve the full prefix: position P-1+t predicts response token t.
           按词元对称裁剪，有效增益之和除以固定预算，而非有效词元数。
           Use symmetric token clipping: r = exp(new - old), c = clip(r, 1-clip_eps, 1+clip_eps).
           Loss = -sum_valid(min(r*A, c*A)) / (B*G*T), irrespective of early stops.
        4. 每次反传前清空梯度，每轮更新一次。 / Clear gradients before each backward;
           take one optimizer step per epoch.

    参数与形状 / Args & Shapes
        prompt_ids: 无填充 / unpadded [B,P]; G = group_size; T = max_new_tokens.
        actor: 确定性因果模型（关闭 dropout） / deterministic causal model (dropout off),
        ids -> logits [B*G,L,V]. optimizer 更新 actor；generator 控制采样。
        optimizer updates the actor; generator drives sampling.
        new, old: 回放与生成时的词元对数概率 / replay and rollout token log-probs [B,G,T].
        验证器返回浮点分数 [B,G]，分数不参与反传。
        Detach the verifier's float scores [B,G].

    返回 / Returns
        字典内张量均脱离计算图。 / Return a dict of detached tensors:
        - ids (仅回答 / responses only), mask (bool), old_log_probs, advantages: [B,G,T].
          除 ids 外，屏蔽位置清零。 / Zero masked entries except in ids.
        - losses: 每轮更新前的损失 / pre-step losses [epochs].

    约束与边界 / Rules & Edge Cases
        采样前要求 G >= 2、T >= 1、epochs >= 1，温度必须为有限正数。
        验证器使用的分数必须有限。违反要求时抛出 ValueError。
        Before sampling, raise ValueError for G < 2, T < 1, epochs < 1, nonfinite or
        nonpositive temperature.
        Before updating, raise ValueError for nonfinite used verifier scores.
        模型可输出 fp16/bf16；概率、分数、损失用 float32。采样与回放均用 logits 除以温度。
        Even with fp16/bf16 outputs, compute probabilities, scores and losses in float32.
        Divide policy logits by temperature in both sampling and replay.

    提示 / Hint
        生成时即固定旧对数概率，冻结采样统计量。不要重新采样或通过生成过程反传。
        Freeze rollout statistics, including generation-time old log-probs, before any updates.
        Never resample between epochs or backpropagate through generation.
    """
    raise NotImplementedError("TODO 22: implement the entire update")
