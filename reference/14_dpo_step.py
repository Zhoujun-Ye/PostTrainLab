"""14. DPO 训练步 / DPO Update Step

Tutorial ZH: ../docs/zh/part2-post-training/ch08_dpo.md
Tutorial EN: ../docs/en/part2-post-training/ch08_dpo.md

概览 / Overview
    从已记录的回答对计算序列分数并更新策略。
    Score recorded response pairs and update the policy without sampling.

测试 / Test: POSTTRAINLAB_TARGET=exercises bash run-test 14
验证参考解 / Check solution: POSTTRAINLAB_TARGET=reference bash run-test 14
"""

import torch
import torch.nn.functional as F


def dpo_step(actor, reference, optimizer, ids, mask, *, beta=.1):
    """对已记录的回答对执行一次 DPO 更新。Take one DPO step on recorded pairs.

    公式与步骤 / Formula & Steps
        1. 批量教师强制回放，不生成新回答。位置 i 预测 i+1，掩码对齐目标。
           Teacher-force recorded sequences in a batched causal forward without
           generation. Position i predicts i+1; mask targets, not inputs.
        2. 对有效回答词元的对数概率求和，再算优选与拒选的分差。
           Sum shifted response log-probs per sequence. For each model,
           margin = chosen score - rejected score.
        3. 反向传播前清空旧梯度，用 optimizer 更新 actor 一次。
           Clear stale gradients before backward. Use optimizer for one actor
           step minimizing mean -log sigmoid(beta * (actor margin - frozen reference margin)).

    参数与形状 / Args & Shapes
        ids, mask (bool): [B,2,L]，优选在前、拒选在后。Chosen first, rejected second.
        actor, reference：因果模型 / causal models returning logits [batch,L,V].
        beta：偏好差的缩放系数。Scale the margin comparison.

    返回 / Returns
        更新前的标量损失，不带梯度。Detached scalar pre-step loss.

    约束与边界 / Rules & Edge Cases
        每行以不计分的提示开头，回答非空，忽略填充。
        Each row starts with unscored prompt tokens and has a nonempty response.
        Ignore padding. 独立实现，冻结参考模型。Do not import other exercises
        or track gradients through reference.
        关闭 dropout；即使输出为 fp16/bf16，概率、评分和损失也用 float32。
        Assume deterministic forwards (dropout off). Compute probabilities,
        scores and losses in float32 even for fp16/bf16 outputs.

    提示 / Hint
        提示提供上下文但不计分。The prompt conditions the first response token without scoring itself.
    """
    optimizer.zero_grad(set_to_none=True)

    def margin(model):
        flat = ids.flatten(0, 1)
        valid = mask.flatten(0, 1)[:, 1:]
        logits = model(flat[:, :-1]).masked_fill(~valid[..., None], 0).float()
        lp = logits.log_softmax(-1).gather(-1, flat[:, 1:, None]).squeeze(-1)
        # A sequence likelihood multiplies conditional probabilities, so logs add.
        scores = lp.masked_fill(~valid, 0).sum(1).view(-1, 2)
        return scores[:, 0] - scores[:, 1]

    with torch.no_grad():
        baseline = margin(reference)
    loss = -F.logsigmoid(beta * (margin(actor) - baseline)).mean()
    loss.backward()
    optimizer.step()
    return loss.detach()
