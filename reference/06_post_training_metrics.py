import torch


def pass_at_k(passed, k):
    n = passed.size(-1)
    if not 1 <= k <= n:
        raise ValueError("Expected 1 <= k <= sample count")
    # Conditional failure probabilities given that all previous draws failed.
    remaining = torch.arange(n, n - k, -1, dtype=torch.float64, device=passed.device)
    success = passed.sum(-1, keepdim=True) / remaining
    return 1 - (1 - success).clamp_min(0).prod(-1)


def majority_at_k(answers, gold, k):
    if not 1 <= k <= answers.size(-1):
        raise ValueError("Expected 1 <= k <= sample count")
    winners = []
    for votes in answers[:, :k]:
        ids, counts = votes.unique(sorted=True, return_counts=True)
        winners.append(ids[counts.argmax()])
    return torch.stack(winners) == gold
