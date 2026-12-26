"""38. 搜索、验证与蒸馏 / Search, Verification and Distillation

Tutorial ZH: [第 27 章](../docs/zh/part4-rsi/ch27_rsi_rl_foundations.md)
Tutorial EN: [Chapter 27](../docs/en/part4-rsi/ch27_rsi_rl_foundations.md)
Tutorial ZH: [第 28 章](../docs/zh/part4-rsi/ch28_rsi_search_distill_evolution.md)
Tutorial EN: [Chapter 28](../docs/en/part4-rsi/ch28_rsi_search_distill_evolution.md)
Tutorial ZH: [第 29 章](../docs/zh/part4-rsi/ch29_rsi_grounding_limits.md)
Tutorial EN: [Chapter 29](../docs/en/part4-rsi/ch29_rsi_grounding_limits.md)

概览 / Overview
比较搜索覆盖率和同一策略不搜索时的留出集表现，检验搜索收益是否转入模型权重。
Compare search coverage with the same policy's unaided held-out accuracy to test transfer.

测试 / Test
    POSTTRAINLAB_TARGET=exercises bash run-test 38
    POSTTRAINLAB_TARGET=reference bash run-test 38
"""

import torch


def verified_loss(logits, candidates, accepted):
    """按题目等权蒸馏通过验证的答案。 / Distill verified answers with equal weight per solved prompt.

    公式与步骤 / Formula & Steps:
        题内对通过样本求平均负对数概率，再对有通过样本的题目求平均。
        Average negative log-probabilities over accepted draws per solved prompt, then average
        over solved prompts.

    参数与形状 / Args & Shapes:
        logits 为策略分数，candidates 为采样答案编号，accepted 为布尔验证结果。
        Policy logits [B,V], sampled answer IDs candidates [B,K], bool accepted [B,K].

    返回 / Returns:
        标量模仿损失。 / Scalar imitation loss.

    约束与边界 / Rules & Edge Cases:
        重复样本按出现次数计入。仅 logits 接收梯度；无成功样本时返回可导零。
        Count duplicates. Only logits receive gradients. No successes means a differentiable zero.

    提示 / Hint:
        同一题通过三次与一次的总权重相同。 / Three passes on one prompt carry the same total
        weight as a single pass on another.
    """
    logs = logits.log_softmax(-1).gather(1, candidates)
    solved = accepted.any(1)
    if not solved.any():
        return logs[accepted].sum()
    # Normalize within each solved prompt before averaging across prompts.
    totals = logs.masked_fill(~accepted, 0).sum(1)
    return -(totals[solved] / accepted.sum(1)[solved]).mean()


@torch.no_grad()
def _pass_at_one(policy, features, truth):
    """精确评估单次作答。 / Evaluate exact Pass@1.

    公式与步骤 / Formula & Steps:
        逐题汇总正确答案概率，再求均值。 / Average the total correct probability per prompt.

    参数与形状 / Args & Shapes:
        策略将特征映射到答案分数。 / policy maps features [B,D] to logits [B,V]; bool truth [B,V].

    返回 / Returns:
        无梯度标量。 / Detached scalar accuracy.

    约束与边界 / Rules & Edge Cases:
        不搜索、不抽样。 / Neither search nor sample.

    提示 / Hint:
        一道题可有多个正确答案。 / A prompt can have multiple correct answers.
    """
    # Sum the mass of all correct answers instead of sampling one.
    return (policy(features).softmax(-1) * truth).sum(-1).mean()


def search_distill_round(policy, optimizer, features, verifier, truth, train, heldout, k, generator):
    """搜索并蒸馏一轮，前后评估无搜索表现。 / Search and distill once, measuring unaided transfer.

    公式与步骤 / Formula & Steps:
        先评估，再清空旧梯度。仅对训练题用给定随机源有放回采样，用训练验证表判定。
        搜索和两次评估均不记录梯度。
        Evaluate first and clear stale gradients. Draw k answers per training prompt via
        torch.multinomial with replacement=True and the supplied generator. Use only train
        verifier decisions. Run search and both evaluations under no_grad.
        若有通过样本，固定候选，带梯度重算训练分数，用 verified_loss 模仿并更新一次。最后再评估。
        If any draw passes, recompute train logits with gradients, imitate the fixed candidates
        via verified_loss and step once. Evaluate the same policy again.

    参数与形状 / Args & Shapes:
        policy 是确定性分类模型，optimizer 更新其参数；验证表与独立真值表分开。
        Deterministic categorical policy maps features [N,D] to logits [N,V]. Bool verifier
        and independent truth tables [N,V]; bool train and heldout [N]; integer k and RNG generator.

    返回 / Returns:
        返回脱离计算图的字典：B 道训练题的候选和判定，以及损失、训练覆盖率和前后留出集指标。
        覆盖率是至少通过一次的训练题占比；留出集用独立真值精确计算无搜索 Pass@1。
        Dict of detached tensors: candidates and bool accepted [B,k] for B training prompts;
        scalars loss, coverage (fraction of train prompts with any pass), before and after
        (exact held-out Pass@1 against truth without search).

    约束与边界 / Rules & Edge Cases:
        划分重叠、任一为空或 k < 1 时抛出 ValueError。无通过样本则跳过更新，损失为标量零。
        Raise ValueError for overlapping or empty splits or k < 1. With no passes, skip
        optimizer.step entirely and return scalar zero loss.
        留出结果不参与训练或选取检查点。 / Never train or select checkpoints on held-out results.

    提示 / Hint:
        逐题累加正确答案的概率再平均，不用抽样估计。
        For exact Pass@1, average the probability mass on true answers across held-out prompts.
    """
    if k < 1 or (train & heldout).any() or not train.any() or not heldout.any():
        raise ValueError("Need positive k and disjoint nonempty splits")
    evaluation = (features[heldout], truth[heldout])
    before = _pass_at_one(policy, *evaluation)
    optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        probs = policy(features[train]).softmax(-1)
        candidates = torch.multinomial(probs, k, replacement=True, generator=generator)
        accepted = verifier[train].gather(1, candidates)
    loss = probs.new_zeros(())
    # Even a zero-gradient optimizer step could change weights via weight decay.
    if accepted.any():
        loss = verified_loss(policy(features[train]), candidates, accepted)
        loss.backward()
        optimizer.step()
    after = _pass_at_one(policy, *evaluation)
    return dict(candidates=candidates, accepted=accepted, loss=loss.detach(),
                coverage=accepted.any(1).float().mean(), before=before, after=after)
