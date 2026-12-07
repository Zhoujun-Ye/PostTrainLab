"""13. Token-level TIS for rollout/training policy mismatch."""

from torch import Tensor


def token_tis_weights(old: Tensor, rollout: Tensor, mask: Tensor, cap: float) -> Tensor:
    """Return detached [B, T] weights from the frozen old/rollout token ratio.

    Both log-prob arrays and bool mask are [B, T]. Upper-cap at cap > 0;
    no lower truncation or rejection. Masked weights are zero.
    """
    raise NotImplementedError("TODO 13: token TIS weights")
