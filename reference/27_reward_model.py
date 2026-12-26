"""27. 奖励建模与验证器审计 / Reward Modeling and Verifier Auditing

Tutorial ZH: [第 16 章](../docs/zh/part2-post-training/ch16_rewards_verifiers.md)
Tutorial EN: [Chapter 16](../docs/en/part2-post-training/ch16_rewards_verifiers.md)

概览：从偏好对学习排序，并检查验证器的错误如何影响奖励。
Overview: Learn rankings from preference pairs and measure how verifier errors bias rewards.

测试 / Test: POSTTRAINLAB_TARGET=exercises bash run-test 27
参考解 / Solution: POSTTRAINLAB_TARGET=reference bash run-test 27
"""

import torch.nn.functional as F


def pairwise_reward_loss(chosen, rejected, margin=None):
    """拟合 Bradley-Terry 偏好。 / Fit Bradley-Terry preferences.

    公式与步骤 / Formula & Steps
        对每对分数计算负对数似然。 / Average the pairwise NLL: -mean(log sigmoid(chosen - rejected - margin)).

    参数与形状 / Args & Shapes
        chosen, rejected: 每对各一个标量分数 / scalar scores per pair [B]; margin: 可选固定间隔 / optional fixed [B].

    返回 / Returns
        平均损失标量。 / Scalar mean loss.

    约束与边界 / Rules & Edge Cases
        None 表示零间隔。只对分数求导，不对间隔求导，不加中心化项。
        None means zero margin. Differentiate only the scores, not the margin. No score-centering term.

    提示 / Hint
        大幅有限分差也应得到有限损失。 / Keep the loss finite even for large finite gaps.
    """
    gap = chosen - rejected
    if margin is not None:
        gap = gap - margin.detach()
    # Avoid taking the log of an underflowed sigmoid.
    return -F.logsigmoid(gap).mean()


def verifier_audit(truth, accepted):
    """审计验证器错误与奖励偏差。 / Audit verifier errors and reward bias.

    公式与步骤 / Formula & Steps
        误报率是错误答案中被接受的比例，漏报率是正确答案中被拒绝的比例。
        FPR = P(accepted | incorrect); FNR = P(rejected | correct).
        偏差为代理奖励均值减真实准确率。 / Bias = mean proxy reward minus true accuracy.

    参数与形状 / Args & Shapes
        truth, accepted: 审核真值与验证器判断 / audited correctness and verifier decisions, bool [N], N > 0.

    返回 / Returns
        三个标量，顺序为 / Three scalars in order: (FPR, FNR, bias).

    约束与边界 / Rules & Edge Cases
        某一类为空时，对应错误率为 NaN。 / Return NaN for a rate with no eligible examples.

    提示 / Hint
        偏差保留正负号，分母为 N。 / Keep the sign of the bias and use all N examples.
    """
    # An empty conditional mean intentionally yields NaN.
    fpr = accepted[~truth].float().mean()
    fnr = (~accepted[truth]).float().mean()
    return fpr, fnr, (accepted.float() - truth.float()).mean()
