def kl_objectives(logits, reference):
    log_p = logits.log_softmax(-1)
    log_q = reference.detach().log_softmax(-1)
    gap = log_q - log_p
    forward = (log_q.exp() * gap).sum(-1)
    reverse = -(log_p.exp() * gap).sum(-1)
    k3 = (log_p.detach().exp() * (gap.expm1() - gap)).sum(-1)
    return forward.mean(), reverse.mean(), k3.mean()


def reward_kl_surrogate(logits, reference):
    log_p = logits.log_softmax(-1)
    reward = reference.detach().log_softmax(-1) - log_p.detach()
    return -(log_p.detach().exp() * reward * log_p).sum(-1).mean()
