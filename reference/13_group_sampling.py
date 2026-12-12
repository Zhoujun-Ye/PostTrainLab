import torch


@torch.no_grad()
def sampling_stats(p, proposal, group_size, budget):
    if group_size < 1 or budget < 0:
        raise ValueError("Invalid group size or budget")
    # Work on the smaller tail to preserve rare successes and failures.
    tail = torch.minimum(p, 1 - p)
    mixed = -(group_size * torch.log1p(-tail)).expm1() - tail.pow(group_size)
    if group_size == 1:
        mixed.zero_()
    mass = proposal * mixed
    rate = mass.sum()
    retained = mass / rate if rate > 0 else torch.zeros_like(mass)
    return mixed, rate * (budget // group_size), retained


@torch.no_grad()
def filter_gradients(mixed, proposal, updates):
    if ((mixed == 0) & (proposal > 0)).any():
        raise ValueError("Retrying an impossible prompt would never stop")
    accepted = mixed * proposal
    raw = accepted @ updates
    return raw, raw / accepted.sum(), proposal @ updates
