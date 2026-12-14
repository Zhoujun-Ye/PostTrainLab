"""8. Per-prompt reliability, oracle coverage and self-consistency."""
import torch
from torch import Tensor


def pass_at_k(passed: Tensor, k: int) -> Tensor:
    """Bool [B,N] outcomes -> float64 [B] unbiased Pass@k, 1 <= k <= N.

    Average over all size-k subsets without replacement; avoid enumerating
    subsets or computing factorials. Reject invalid k. k=1 is Pass@1.
    """
    B, N = passed.shape
    if k < 1 or k > N:
        raise ValueError("Invalid k")

    c = passed.sum(dim=1).to(torch.float64)  # [B]
    prob_all_wrong = torch.ones(B, dtype=torch.float64, device=passed.device)  # [B]

    for i in range(k):
        prob_all_wrong *= (N - c - i) / (N - i)
    return 1.0 - prob_all_wrong  # [B]
    

def majority_at_k(answers: Tensor, gold: Tensor, k: int) -> Tensor:
    """Integer [B,N] parsed IDs and [B] gold -> bool [B] modal correctness.

    Vote on the first k samples only. Ties go to the smallest answer ID,
    not the gold or the first sample. Require 1 <= k <= N.
    """
    B, N = answers.shape

    if k < 1 or k > N:
        raise ValueError("Invalid k")

    selected_answers = answers[:, :k]  # [B, k]
    predicted = torch.mode(selected_answers, dim=1).values  # [B]
    return predicted == gold  # [B]
