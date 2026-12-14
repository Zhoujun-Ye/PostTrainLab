import torch


@torch.no_grad()
def token_coefficients(action_mask, turn_ids, credit):
    tokens = torch.zeros_like(action_mask, dtype=credit.dtype)
    turns = torch.zeros_like(tokens)
    if not action_mask.any():
        return tokens, turns
    rows, cols = action_mask.nonzero(as_tuple=True)
    keys = torch.stack((rows, turn_ids[rows, cols]), dim=1)
    _, inverse, counts = keys.unique(dim=0, return_inverse=True, return_counts=True)
    tokens[rows, cols] = credit[rows] / rows.numel()
    turns[rows, cols] = credit[rows] / (counts.numel() * counts[inverse])
    return tokens, turns


@torch.no_grad()
def task_shares(coefficients, task_ids, num_tasks):
    mass = coefficients.new_zeros(num_tasks)
    mass.scatter_add_(0, task_ids, coefficients.abs().sum(1))
    return mass / mass.sum() if mass.any() else mass
