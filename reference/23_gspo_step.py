"""23. GSPO 序列级更新 / Sequence-Level GSPO

Tutorial ZH: [第 11 章](../docs/zh/part2-post-training/ch11_gspo.md)
Tutorial EN: [Chapter 11](../docs/en/part2-post-training/ch11_gspo.md)

概览：每条回答只裁剪一个比率，长短回答权重相同。
Overview: Clip one ratio per response so long and short answers count equally.
独立实现，不导入其他练习。 / Standalone: do not import other exercises.

测试 / Test: POSTTRAINLAB_TARGET=exercises bash run-test 23
参考解 / Solution: POSTTRAINLAB_TARGET=reference bash run-test 23
"""

import math

import torch
import torch.nn.functional as F


def gspo_step(actor, optimizer, prompt_ids, verify, generator, *,
              group_size, max_new_tokens, temperature=1., epochs=2, clip_eps=(3e-4, 4e-4)):
    """采样后用固定回答训练 GSPO。 / Train GSPO on a fixed rollout batch.

    公式与步骤 / Formula & Steps
        1. 每条提示连续复制 G 次，无梯度自回归采样 T 步。所有行都抽样，包括已结束的行。
           Repeat each prompt G times in prompt-major order. Draw autoregressively without
           gradients for T steps, even on finished rows, using
           torch.multinomial(probs, 1, generator=generator).
           保留首个 EOS 0，屏蔽后续抽样。 / Include the first EOS 0; mask later draws.
        2. 每批只调用一次验证器。 / Call verify(ids, mask) once per batch on responses [B,G,T].
           按提示用总体标准差标准化。 / Per prompt: A = (score - mean) / (population std + 1e-6).
           将回答优势广播到有效词元。 / Broadcast each response advantage to its valid tokens.
        3. 每轮用完整提示和固定回答做一次可微批量前向，位置 P-1+t 预测回答词元 t。
           Each epoch, teacher-force the fixed prompt + response in one differentiable
           batched forward. Preserve the full prefix: position P-1+t predicts response token t.
           每条回答先对有效对数比率取平均，再取指数并裁剪。按回答等权平均。
           Use one ratio per sequence: r = exp(mean_valid(new - old)), c = clip(r, 1-low, 1+high).
           Loss = -mean_sequences(min(r*A, c*A)). clip_eps 可用论文的上下容差或对称标量。
           Use the paper's (low, high) tolerances (3e-4, 4e-4) or a symmetric scalar.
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
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Expected positive finite temperature")
    if group_size < 2 or max_new_tokens < 1 or epochs < 1:
        raise ValueError("Expected group_size >= 2 and positive max_new_tokens and epochs")
    batch, length = prompt_ids.shape

    def selected(model):
        logits = model(seq[:, :-1])[:, length - 1:].float() / temperature
        index = ids.reshape(-1, max_new_tokens, 1)
        logits = logits.masked_fill(~mask.flatten(0, 1)[..., None], 0)
        lp = logits.log_softmax(-1).gather(-1, index)
        return lp.reshape_as(ids).masked_fill(~mask, 0)

    with torch.no_grad():
        seq = prompt_ids.repeat_interleave(group_size, dim=0)
        sampled_logp = []
        for _ in range(max_new_tokens):
            logits = actor(seq)[:, -1].float() / temperature
            probs = logits.softmax(-1)
            draw = torch.multinomial(probs, 1, generator=generator)
            sampled_logp.append(logits.log_softmax(-1).gather(1, draw))
            seq = torch.cat((seq, draw), dim=1)
        ids = seq[:, length:].reshape(batch, group_size, max_new_tokens)
        # Count only earlier EOS tokens so the first EOS still contributes.
        mask = F.pad(ids[..., :-1].eq(0).cumsum(-1), (1, 0)).eq(0)
        old = torch.cat(sampled_logp, dim=1).reshape_as(ids).masked_fill(~mask, 0)
        scores = verify(ids, mask).detach().float()
        if not torch.isfinite(scores).all():
            raise ValueError("Nonfinite verifier score")
        std, mean = torch.std_mean(scores, dim=1, correction=0, keepdim=True)
        credit = ((scores - mean) / (std + 1e-6)).unsqueeze(-1)
        advantages = credit.expand_as(old).masked_fill(~mask, 0)

    losses = []
    low, high = clip_eps if isinstance(clip_eps, tuple) else (clip_eps, clip_eps)
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        new = selected(actor)
        # Zeroed log-ratios add nothing; divide by the actual response length.
        ratio = ((new - old).sum(-1) / mask.sum(-1)).exp()
        clipped = ratio.clamp(1 - low, 1 + high)
        loss = -torch.minimum(ratio * credit.squeeze(-1), clipped * credit.squeeze(-1)).mean()
        losses.append(loss.detach())
        loss.backward()
        optimizer.step()
    return dict(ids=ids, mask=mask, old_log_probs=old, advantages=advantages,
                losses=torch.stack(losses))
