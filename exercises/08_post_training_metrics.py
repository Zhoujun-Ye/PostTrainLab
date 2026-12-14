"""8. Per-prompt reliability, oracle coverage and self-consistency."""
import torch
from torch import Tensor


def pass_at_k(passed: Tensor, k: int) -> Tensor:
    """Bool [B,N] outcomes -> float64 [B] unbiased Pass@k, 1 <= k <= N.

    Average over all size-k subsets without replacement; avoid enumerating
    subsets or computing factorials. Reject invalid k. k=1 is Pass@1.
    """
    raise NotImplementedError("TODO 8: pass_at_k")
    

def majority_at_k(answers: Tensor, gold: Tensor, k: int) -> Tensor:
    """Integer [B,N] parsed IDs and [B] gold -> bool [B] modal correctness.

    Vote on the first k samples only. Ties go to the smallest answer ID,
    not the gold or the first sample. Require 1 <= k <= N.
    """
    raise NotImplementedError("TODO 8: majority_at_k")
