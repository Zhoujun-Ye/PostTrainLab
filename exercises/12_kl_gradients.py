"""12. Enumerate a categorical vocabulary to disentangle KL values and gradients."""
from torch import Tensor
import torch
import torch.nn.functional as F


def kl_objectives(logits: Tensor, reference: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Three scalar batch means on [B,V] logits: forward, reverse, sampled k3.

    Let p be the current policy and q the frozen reference. Compute KL(q||p),
    KL(p||q), and the exact average of u - log(u) - 1 with u=q/p over
    tokens drawn from p. Freeze ONLY the sampling weights in the last
    expectation, not p inside u. No Monte Carlo. Use finite moderate logits.
    """
    raise NotImplementedError("TODO 12: kl_objectives")


def reward_kl_surrogate(logits: Tensor, reference: Tensor) -> Tensor:
    """Scalar loss for ascent on frozen rewards log q - log p, sampled under p.

    Exact enumeration at a fresh policy, same batch reduction as above.
    Hold samples' probabilities and rewards fixed; differentiate log p only.
    Compare gradients, not the scalar surrogate, to the two KLs.
    """
    raise NotImplementedError("TODO 12: reward_kl_surrogate")
