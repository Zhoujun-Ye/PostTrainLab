"""13. Prompt sampling, rejection filters and a fixed rollout budget."""
from torch import Tensor


def sampling_stats(p: Tensor, proposal: Tensor, group_size: int, budget: int) -> tuple[Tensor, Tensor, Tensor]:
    """For [N] pass probabilities and normalized prompt weights, return:

    mixed probabilities [N] for independent binary trials, expected number
    of retained groups (scalar) from floor(budget/G) fresh groups, and
    prompt distribution [N] after global rejection. If acceptance is
    impossible use zero weights. Require G >= 1 and budget >= 0.
    """
    raise NotImplementedError("TODO 13a: mixed-group budget")


def filter_gradients(mixed: Tensor, proposal: Tensor, updates: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """[N,D] updates are mean ascent vectors CONDITIONAL on a mixed group.

    Return [D] expectations for unfiltered sampling (zero update on unmixed),
    fresh prompt resampling until accepted, and retrying within the same
    prompt until accepted. Use equal group weighting and no KL. Reject
    within-prompt retry if a positive-mass prompt cannot be accepted.
    """
    raise NotImplementedError("TODO 13b: gradient scale vs direction")
