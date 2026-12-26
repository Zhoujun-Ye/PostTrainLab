"""36. 树分支与锚点归因 / Tree and Anchor Credit Assignment

Tutorial ZH: [第 23 章](../docs/zh/part3-agentic-rl/ch23_agentic_tree_gigpo.md)
Tutorial EN: [Chapter 23](../docs/en/part3-agentic-rl/ch23_agentic_tree_gigpo.md)

概览 / Overview
区分局部分支诊断、GiGPO 的同状态比较与 Tree-GRPO 的整条轨迹评分。
Distinguish local branch diagnostics, GiGPO state comparisons and Tree-GRPO trajectory credit.

测试 / Test
    POSTTRAINLAB_TARGET=exercises bash run-test 36
"""

from torch import Tensor


def tree_branch_advantages(leaf_returns: Tensor, mask: Tensor) -> Tensor:
    """在共享前缀处比较子分支。 / Compare child edges at one shared prefix.

    公式与步骤 / Formula & Steps:
        子节点取自身有效叶子的均值，减去父节点所有有效叶子的均值。
        Edge advantage = child mean return minus the mean over all valid leaves of the parent.

    参数与形状 / Args & Shapes:
        leaf_returns 与布尔 mask 为 [K,S]，每个子节点最多 S 个叶子。
        leaf_returns and bool mask [K,S] cover K children with up to S leaves each.

    返回 / Returns:
        脱离计算图的局部边优势。 / Detached local edge advantages [K].

    约束与边界 / Rules & Edge Cases:
        每个子节点至少有一个有效叶子。父基线不能等权平均 K 个子均值。
        Each child has at least one valid leaf. Do not weight the K child means equally.

    提示 / Hint:
        这是局部诊断，不是 36c 的轨迹估计量。 / This diagnostic is not the trajectory-level
        Tree-GRPO estimator in 36c.
    """
    raise NotImplementedError("TODO 36a: local branch credit")


def gigpo_advantages(returns: Tensor, anchors: Tensor, mask: Tensor, episode_advantages: Tensor,
                     step_weight: float, std_eps: float = 1e-6) -> Tensor:
    """用 GiGPO 合并轨迹优势和锚点局部优势。 / Combine episode and anchor credit with GiGPO.

    公式与步骤 / Formula & Steps:
        在每个任务内，对同一锚点的所有有效访问做标准化，再加回轨迹优势。
        Within each task, pool all valid visits to each anchor. For each discounted return R,
        z = (R - mean) / (population_std + std_eps); credit = episode_advantage + step_weight * z.

    参数与形状 / Args & Shapes:
        已折扣的轮回报、整数锚点和布尔掩码按任务、轨迹、轮排列。
        Discounted returns, integer anchors and bool mask [B,G,T]; episode_advantages [B,G].
        step_weight and std_eps (default 1e-6) are scalars.

    返回 / Returns:
        脱离计算图的逐轮优势。 / Detached turn credit [B,G,T].

    约束与边界 / Rules & Edge Cases:
        不可跨任务分组。回报相同的组（含单例）的局部项为零；填充处总优势为零。
        Never group across tasks. Constant groups including singletons get zero local credit.
        Zero the entire output at padding.

    提示 / Hint:
        单次访问仍保留轨迹优势。 / A singleton still inherits its episode advantage.
    """
    raise NotImplementedError("TODO 36b: GiGPO anchor credit")


def tree_grpo_advantages(returns: Tensor, mask: Tensor, std_eps: float = 1e-6) -> Tensor:
    """按 Tree-GRPO 公式 6–7 计算轨迹优势。 / Score trajectories with Tree-GRPO Eqs. 6–7.

    公式与步骤 / Formula & Steps:
        每条有效回报分别在树内和题目内标准化，再相加。两项都用总体标准差。
        Add within-tree and prompt-wide z-scores, each (R - mean) / (population_std + std_eps).

    参数与形状 / Args & Shapes:
        returns 与布尔 mask 为 [B,M,S]：每题 M 棵树，每树最多 S 条完整轨迹。
        returns and bool mask [B,M,S]: B prompts, M trees each, up to S completed trajectories
        per tree. std_eps is a scalar (default 1e-6).

    返回 / Returns:
        脱离计算图的轨迹优势。 / Detached trajectory advantages [B,M,S].

    约束与边界 / Rules & Edge Cases:
        若组内回报相同，仅该项为零。忽略填充和空树，填充位输出零。
        A constant group contributes zero for that term. Ignore padding (including NaNs)
        and empty trees; zero all padded outputs.

    提示 / Hint:
        题目内汇总所有有效轨迹，不是树均值。 / Pool valid trajectories, not tree means, per prompt.
    """
    raise NotImplementedError("TODO 36c: intra-tree plus inter-tree credit")
