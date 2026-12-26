"""28. 奖励模型更新 / Reward Model Step

Tutorial ZH: [第 16 章](../docs/zh/part2-post-training/ch16_rewards_verifiers.md)
Tutorial EN: [Chapter 16](../docs/en/part2-post-training/ch16_rewards_verifiers.md)

概览：用回答末位的奖励分数训练成对偏好模型。
Overview: Train on paired preferences using scores at the ends of responses.
独立实现，不导入其他练习。 / Standalone: do not import other exercises.

测试 / Test: POSTTRAINLAB_TARGET=exercises bash run-test 28
参考解 / Solution: POSTTRAINLAB_TARGET=reference bash run-test 28
"""

import torch
import torch.nn.functional as F


def reward_model_step(model, optimizer, ids, mask):
    """用一批偏好对更新奖励模型。 / Fit one Bradley-Terry batch.

    公式与步骤 / Formula & Steps
        1. 保留完整上下文，读取最后一个有效回答词元本身的分数，不移位。
           Preserve the full context. Read the last valid response token's own score, without shifting.
        2. 最小化成对负对数似然。 / Minimize -mean(log sigmoid(chosen - rejected)).
        3. 反传前清空梯度，更新一次。 / Clear gradients before backward and step the optimizer once.

    参数与形状 / Args & Shapes
        ids, bool mask: [B,2,L]，先优选后拒选；mask 标记回答。 / Chosen then rejected; mask marks responses.
        model: 每个位置输出一个奖励 / one reward per position [2B,L,1].

    返回 / Returns
        更新前的分数与损失，均脱离计算图。 / Detached pre-step (scores [B,2], scalar loss).

    约束与边界 / Rules & Edge Cases
        回答均非空。模型前向确定，关闭 dropout。概率、分数与损失用 float32。
        Responses are nonempty. Assume deterministic forwards (dropout off).
        Compute probabilities, scores and losses in float32 even for fp16/bf16 outputs.

    提示 / Hint
        回答不一定从位置零开始。 / Response length alone does not locate the final token.
    """
    optimizer.zero_grad(set_to_none=True)
    values = model(ids.flatten(0, 1)).float().reshape_as(ids)
    positions = torch.arange(ids.size(-1), device=ids.device)
    # Reward heads score the current position, not the next token.
    last = positions.masked_fill(~mask, -1).amax(-1, keepdim=True)
    scores = values.gather(-1, last).squeeze(-1)
    loss = -F.logsigmoid(scores[:, 0] - scores[:, 1]).mean()
    loss.backward()
    optimizer.step()
    return scores.detach(), loss.detach()
