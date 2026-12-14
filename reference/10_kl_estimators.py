import torch


@torch.no_grad()
def sampled_kl(log_p, log_q, mask):
    delta = (log_q - log_p).masked_fill(~mask, 0)
    return -delta, delta.expm1() - delta


@torch.no_grad()
def shape_token_rewards(kl, scores, mask, beta):
    indices = torch.arange(mask.size(1), device=mask.device).expand_as(mask)
    last = indices.masked_fill(~mask, -1).amax(dim=1, keepdim=True)
    terminal_scores = torch.where(indices == last, scores[:, None], 0.)
    return terminal_scores - beta * kl.masked_fill(~mask, 0)
