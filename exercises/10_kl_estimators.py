"""10. Sampled reference KL and token reward shaping for RLHF."""
import torch
from torch import Tensor


def sampled_kl(log_p: Tensor, log_q: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
    """Return detached per-token (k1, k3) estimates of KL(p || q).

    All inputs have shape [B, T]; mask is bool. Tokens were sampled from p,
    and q is a fixed reference. k1 is the sampled log p minus log q. k3
    is the nonnegative control-variate estimator based on q/p. Invalid
    entries return exact zeros. Preserve FP64 for very small log ratios.
    """
    raise NotImplementedError("TODO 10: sampled_kl")


def shape_token_rewards(kl: Tensor, scores: Tensor, mask: Tensor, beta: float) -> Tensor:
    """Return detached [B, T] RLHF rewards given kl and bool mask [B, T].

    Penalize each valid token by its beta-scaled KL; add scores [B] only
    on each row's last valid token, not necessarily the last column.
    Ignore scores on empty rows, even if nonfinite. Masked positions are zero.
    """
    raise NotImplementedError("TODO 10: shape_token_rewards")
