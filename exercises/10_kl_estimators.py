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
    dtype = torch.promote_types(log_p.dtype, log_q.dtype)
    if dtype in (torch.float16, torch.bfloat16):
        dtype = torch.float32
    log_p = log_p.to(dtype)
    log_q = log_q.to(dtype)
    d = log_p - log_q

    k1 = d * mask

    k3 = torch.expm1(-d) + d
    k3 = k3.clamp_min(0.0)
    k3 = k3 * mask

    return k1.detach(), k3.detach()


def shape_token_rewards(kl: Tensor, scores: Tensor, mask: Tensor, beta: float) -> Tensor:
    """Return detached [B, T] RLHF rewards given kl and bool mask [B, T].

    Penalize each valid token by its beta-scaled KL; add scores [B] only
    on each row's last valid token, not necessarily the last column.
    Ignore scores on empty rows, even if nonfinite. Masked positions are zero.
    """
    rewards = -beta * kl
    rewards = rewards * mask

    B, T = mask.shape

    # Add scores to the last valid token in each row
    positions = torch.arange(T, device=mask.device).expand(B, T) # [B, T]
    last_indices = (positions * mask).max(dim=1).values  # [B]

    last_mask = mask & (positions == last_indices.unsqueeze(1)) # [B, T]

    score_bonus = last_mask.to(rewards.dtype) * scores.unsqueeze(1) # [B, T]

    rewards = rewards + score_bonus

    return rewards.detach()
