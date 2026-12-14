"""37. Turn-boundary credit and VinePPO-style branching estimates."""

from torch import Tensor


def turn_gae(rewards: Tensor, values: Tensor, next_values: Tensor, terminated: Tensor, truncated: Tensor,
             gamma: float, lam: float) -> tuple[Tensor, Tensor]:
    """Return detached turn advantages and lambda-return targets, both [B,T].

    rewards, values, next_values and the two bool flags are [B,T].
    gamma and lam are scalars.

    No padding: each row is a window of transitions, possibly across resets.
    next_values scores the actual next observation before any reset. True
    termination stops bootstrap and trace recursion. Time-limit truncation
    stops recursion but still bootstraps from next_values. At a window end
    use the one-step bootstrap without a following residual.
    """
    raise NotImplementedError("TODO 37a: turn GAE with separate boundaries")


def vine_prefix_values(returns: Tensor, mask: Tensor) -> Tensor:
    """Return detached [B] prefix values from [B, S] continuation returns.

    Each row has at least one valid branch (bool mask). Assume all branches
    for a prefix used the same continuation policy and budget. No tree search.
    """
    raise NotImplementedError("TODO 37b: VinePPO prefix values")


def split_actor_critic_targets(rewards: Tensor, values: Tensor, next_values: Tensor, terminated: Tensor,
                               truncated: Tensor, gamma: float, actor_lam: float) -> tuple[Tensor, Tensor]:
    """Return detached actor advantages and critic targets with different lambda.

    Inputs and boundary semantics match turn_gae. Use actor_lam for actor
    advantages and lambda=1 for critic targets. This is the VAPO-inspired
    target split only; the caller supplies lambda instead of adapting it.
    """
    raise NotImplementedError("TODO 37c: separate actor and critic targets")
