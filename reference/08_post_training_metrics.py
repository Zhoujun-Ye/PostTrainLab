"""8. 后训练评估指标 / Post-Training Metrics

教程 / Tutorial:
    中文: docs/zh/part2-post-training/ch06_sft_midtraining.md
    English: docs/en/part2-post-training/ch06_sft_midtraining.md

背景 / Overview:
    逐提示比较单次可靠性、候选覆盖率和多数投票的自洽性。抽到正确答案并不代表投票能选中它。
    Compare single-draw reliability, oracle coverage and self-consistency per prompt. A correct candidate need not win the vote.

验证 / Test:
    POSTTRAINLAB_TARGET=reference bash run-test 8
"""

import torch


def pass_at_k(passed, k):
    """估计至少一次通过的概率。 / Estimate the chance of at least one success.

    公式与步骤 / Formula & Steps:
        对所有等可能的无放回 k 元子集取平均。每行有 c 个成功时：
        Average over all size-k subsets without replacement. For c successes in a row:
        Pass@k = 1 - C(N-c, k) / C(N, k).

    参数与形状 / Args & Shapes:
        - passed: bool [B, N] 每个提示的样本结果 / sample outcomes per prompt
        - k: int 抽取数量 / subset size

    返回 / Returns:
        float64 [B] 每个提示的无偏估计。 / Unbiased per-prompt estimates, float64 [B].

    约束与边界 / Rules & Edge Cases:
        若不满足 1 <= k <= N，抛出 ValueError。不得枚举子集或计算阶乘。k=1 即单次通过率。
        Raise ValueError unless 1 <= k <= N. Do not enumerate subsets or compute
        factorials. Pass@1 is the observed success rate.

    提示 / Hint:
        已连续失败几次后，还剩多少失败样本？ / After several failures, how many failures remain?
    """
    n = passed.size(-1)
    if not 1 <= k <= n:
        raise ValueError("Expected 1 <= k <= sample count")
    # Conditional failure probabilities given that all previous draws failed.
    remaining = torch.arange(n, n - k, -1, dtype=torch.float64, device=passed.device)
    success = passed.sum(-1, keepdim=True) / remaining
    return 1 - (1 - success).clamp_min(0).prod(-1)


def majority_at_k(answers, gold, k):
    """判断众数答案是否正确。 / Check whether the modal answer is correct.

    公式与步骤 / Formula & Steps:
        仅统计前 k 个答案，选出频数最高的 ID，再与标准答案比较。
        Count only the first k samples. Compare the most frequent ID with gold after voting.

    参数与形状 / Args & Shapes:
        - answers: [B, N] 已解析的整数答案 ID / parsed integer answer IDs
        - gold: [B] 整数标准答案 ID / integer correct IDs
        - k: int 投票样本数 / number of votes

    返回 / Returns:
        bool [B] 每个提示的投票正误。 / One boolean verdict per prompt.

    约束与边界 / Rules & Edge Cases:
        若不满足 1 <= k <= N，抛出 ValueError。平票选最小 ID，不偏向标准答案或首个样本。
        Raise ValueError unless 1 <= k <= N. Break ties by smallest ID, never by
        gold or sample order.

    提示 / Hint:
        区分投票范围与平票规则。 / Does changing vote order within the first k change the winner?
    """
    if not 1 <= k <= answers.size(-1):
        raise ValueError("Expected 1 <= k <= sample count")
    winners = []
    for votes in answers[:, :k]:
        ids, counts = votes.unique(sorted=True, return_counts=True)
        # Sorted IDs make the first maximum the smallest tied answer.
        winners.append(ids[counts.argmax()])
    return torch.stack(winners) == gold
