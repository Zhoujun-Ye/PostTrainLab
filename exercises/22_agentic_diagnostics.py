"""22. On-policy gradient weights before shared network Jacobians."""
from torch import Tensor


def token_coefficients(action_mask: Tensor, turn_ids: Tensor, credit: Tensor) -> tuple[Tensor, Tensor]:
    """Return two [B,T] ascent coefficients at new == old, before clipping.

    Given signed episode advantages [B], bool action mask and zero-based
    turn IDs [B,T] (-1 for observations), compute dJ/dlogp for token-mean
    DAPO and equal-nonempty-turn GSPO. Repeated IDs in different episodes
    are unrelated. Ignore gaps in numbering, zero observations, detach
    outputs. All-empty batches give zeros.
    """
    raise NotImplementedError("TODO 22a: token vs turn weighting")


def task_shares(coefficients: Tensor, task_ids: Tensor, num_tasks: int) -> Tensor:
    """[B,T] coefficients and [B] task IDs -> normalized absolute mass [num_tasks].

    Sum magnitudes before grouping; empty tasks and zero-total batches get
    zero. This measures scalar weight, not the norm of a parameter gradient.
    """
    raise NotImplementedError("TODO 22b: effective task mixture")
