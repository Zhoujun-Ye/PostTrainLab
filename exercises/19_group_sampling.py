"""19. Prompt sampling, rejection filters and a fixed rollout budget."""
from torch import Tensor


def sampling_stats(p: Tensor, proposal: Tensor, group_size: int, budget: int) -> tuple[Tensor, Tensor, Tensor]:
    """Given pass probabilities p [N] and normalized prompt weights
    proposal [N], let G = group_size. Return three detached tensors:

    probabilities [N] of both passes and failures in G independent
    trials, expected number of mixed groups (scalar) from floor(budget/G)
    fresh groups, and prompt distribution [N] after global rejection.
    If acceptance is impossible, use zero weights.
    Raise ValueError for G < 1 or budget < 0.
    """
    raise NotImplementedError("TODO 19a: mixed-group budget")


def filter_gradients(mixed: Tensor, proposal: Tensor, updates: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """[N,D] updates are mean ascent vectors CONDITIONAL on a mixed group.

    Given mixed [N] and proposal [N], return detached [D] expectations
    for unfiltered sampling (zero update on unmixed groups),
    fresh prompt resampling until accepted, and retrying within the same
    prompt until accepted. Use equal group weighting and no KL. Raise
    ValueError if a positive-mass prompt cannot be accepted.
    """
    raise NotImplementedError("TODO 19b: gradient scale vs direction")
