import torch


def verified_loss(logits, candidates, accepted):
    logs = logits.log_softmax(-1).gather(1, candidates)
    solved = accepted.any(1)
    if not solved.any():
        return logs[accepted].sum()
    totals = logs.masked_fill(~accepted, 0).sum(1)
    return -(totals[solved] / accepted.sum(1)[solved]).mean()


@torch.no_grad()
def _pass_at_one(policy, features, truth):
    return (policy(features).softmax(-1) * truth).sum(-1).mean()


def search_distill_round(policy, optimizer, features, verifier, truth, train, heldout, k, generator):
    if k < 1 or (train & heldout).any() or not train.any() or not heldout.any():
        raise ValueError("Need positive k and disjoint nonempty splits")
    evaluation = (features[heldout], truth[heldout])
    before = _pass_at_one(policy, *evaluation)
    optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        probs = policy(features[train]).softmax(-1)
        candidates = torch.multinomial(probs, k, replacement=True, generator=generator)
        accepted = verifier[train].gather(1, candidates)
    loss = probs.new_zeros(())
    if accepted.any():
        loss = verified_loss(policy(features[train]), candidates, accepted)
        loss.backward()
        optimizer.step()
    after = _pass_at_one(policy, *evaluation)
    return dict(candidates=candidates, accepted=accepted, loss=loss.detach(),
                coverage=accepted.any(1).float().mean(), before=before, after=after)
