"""26. 在策略蒸馏更新 / On-Policy Distillation Step

Tutorial ZH: [第 13 章](../docs/zh/part2-post-training/ch13_opd.md)
Tutorial EN: [Chapter 13](../docs/en/part2-post-training/ch13_opd.md)

概览：学生生成回答，教师在相同前缀上为采样动作打分。
Overview: The student generates responses; the teacher scores those actions in context.
独立实现，不导入其他练习。 / Standalone: do not import other exercises.

测试 / Test: POSTTRAINLAB_TARGET=exercises bash run-test 26
参考解 / Solution: POSTTRAINLAB_TARGET=reference bash run-test 26
"""

import math
import torch
import torch.nn.functional as F


def opd_step(student, teacher, optimizer, prompt_ids, generator, *, max_new_tokens, temperature=1.):
    """用学生前缀做一次局部反向 KL 更新。 / Make one local reverse-KL update on student prefixes.

    公式与步骤 / Formula & Steps
        1. 学生无梯度自回归采样 T 步，每步对所有行抽样，包括已结束的行。
           Sample autoregressively from the student without gradients for T steps.
           On every step draw for every row using torch.multinomial(probs, 1, generator=generator).
           保留首个 EOS 0，屏蔽其后抽样。 / Include the first EOS 0; mask subsequent draws.
        2. 保留完整前缀，学生对固定提示和回答做一次可微批量前向。教师在相同前缀上无梯度打分。
           Teacher-force the fixed prompt + response in one differentiable batched student
           forward. Score the same full prefixes with the teacher under no_grad.
           位置 P-1+t 预测回答词元 t。 / Position P-1+t predicts response token t.
        3. 如 25a，按采样编号取学生与教师对数概率 s、t，冻结优势，仅对有效词元求平均。
           As in 25a, gather student and teacher log-probs s and t at sampled ids.
           Frozen advantage A = t - s.detach(); ratio = exp(s - s.detach()).
           最小化 / Minimize mean_valid(-ratio * A).
        4. 反传前清空梯度，只更新学生。 / Clear gradients before backward; step the student optimizer once.

    参数与形状 / Args & Shapes
        prompt_ids: 无填充 / unpadded [B,P]; T = max_new_tokens; generator: 采样随机源 / sampling RNG.
        student, teacher: 确定性因果模型，关闭 dropout / deterministic causal models with dropout off.
        两者均输出 / Both return logits [B,L,V].

    返回 / Returns
        脱离计算图的三元组 / Detached (ids, mask, loss): 回答 / response ids and bool mask [B,T],
        更新前标量损失，可为负。 / Scalar pre-step estimate, which can be negative.

    约束与边界 / Rules & Edge Cases
        T < 1 或温度非正、非有限时抛出 ValueError。
        Raise ValueError for max_new_tokens < 1 or nonpositive/nonfinite temperature.
        采样与回放都只将学生 logits 除以温度，教师温度始终为 1。
        Divide only student logits by temperature in sampling and replay; teacher temperature is 1.
        即使模型输出 fp16/bf16，概率、分数和损失仍用 float32。
        Compute probabilities, scores and losses in float32 even for fp16/bf16 outputs.

    提示 / Hint
        不要重采样或通过生成过程反传。比率数值为 1，梯度却来自它。
        Never resample or backpropagate through generation. The unit ratio carries the gradient.
    """
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be >= 1")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")

    B, P = prompt_ids.shape
    T = max_new_tokens
    input_ids = prompt_ids
    finished = torch.zeros(B, dtype=torch.bool, device=prompt_ids.device)
    response_masks = []

    with torch.no_grad():
        for t in range(T):
            logits = student(input_ids)[:, -1, :].float() / temperature # [B, V]
            probs = logits.softmax(dim=-1) # [B, V]
            next_token = torch.multinomial(probs, 1, generator=generator) # [B, 1]

            # Check the previous state so EOS itself remains valid.
            response_masks.append(~finished) # [B]
            finished = finished | next_token.squeeze(-1).eq(0)
            input_ids = torch.cat([input_ids, next_token], dim=-1) # [B, P+t+1]

        ids = input_ids[:, P:] # [B, T]
        mask = torch.stack(response_masks, dim=1) # [B, T]

    def response_log_probs(model, temp):
        logits = model(input_ids[:, :-1])[:, P-1:, :].float() / temp # [B, T, V]
        logits = logits.masked_fill(~mask.unsqueeze(-1), 0.0)
        log_probs = F.log_softmax(logits, dim=-1) # [B, T, V]
        return log_probs.gather(-1, ids.unsqueeze(-1)).squeeze(-1) # [B, T]

    with torch.no_grad():
        # The teacher keeps its native distribution regardless of student temperature.
        teacher_log_probs = response_log_probs(teacher, 1.0) # [B, T]

    new_log_probs = response_log_probs(student, temperature) # [B, T]
    # One deterministic replay before any update recovers the rollout policy.
    old_log_probs = new_log_probs.detach() # [B, T]
    advantages = (teacher_log_probs - old_log_probs).masked_fill(~mask, 0.0) # [B, T]

    ratio = (new_log_probs - old_log_probs).exp() # [B, T]
    policy_loss_per_token = -ratio * advantages # [B, T]
    loss = policy_loss_per_token.sum() / mask.sum() # scalar

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    return ids, mask, loss.detach()
