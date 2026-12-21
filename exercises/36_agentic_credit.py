"""36. Compare branch-based credit with reuse of visited anchor states."""

from torch import Tensor


def tree_branch_advantages(leaf_returns: Tensor, mask: Tensor) -> Tensor:
    """Return detached [K] local edge advantages at one shared tree prefix.

    Inputs [K, S] contain leaves under each of K children; each child has
    at least one valid leaf in bool mask. A child's value is its leaf mean.
    The parent baseline averages all valid leaves, not the K child means.
    Return child minus parent. This local diagnostic is distinct from
    the trajectory-level Tree-GRPO estimator in 36c.
    """
    raise NotImplementedError("TODO 36a: local branch credit")


def gigpo_advantages(returns: Tensor, anchors: Tensor, mask: Tensor, episode_advantages: Tensor,
                     step_weight: float, std_eps: float = 1e-6) -> Tensor:
    """Return detached [B, G, T] episode plus weighted local advantages.

    returns already contains discounted turn returns. anchors are integers
    and mask is bool, both [B, G, T]. Within each task B, standardize returns
    of all valid visits with the same anchor, using population std + std_eps.
    Constant groups, including singletons, get zero local credit. Add episode_advantages [B, G] plus the
    step_weight-scaled local term. Never group across tasks; padding is zero.
    """
    raise NotImplementedError("TODO 36b: GiGPO anchor credit")


def tree_grpo_advantages(returns: Tensor, mask: Tensor, std_eps: float = 1e-6) -> Tensor:
    """Tree-GRPO Eqs. 6-7: detached trajectory credit [B, M, S].

    Each prompt has M trees with up to S completed trajectories each.
    Add two z-scores per valid return: within its tree and across all
    valid trajectories of its prompt (not tree means). Use population
    std + std_eps for each. Constant groups give zero for that term.
    Ignore bool-masked padding, including empty trees, and zero its output.
    """
    raise NotImplementedError("TODO 36c: intra-tree plus inter-tree credit")
