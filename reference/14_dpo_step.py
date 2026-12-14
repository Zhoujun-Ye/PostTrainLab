"""14. Standalone dpo update. Do not import other exercises."""

import torch
import torch.nn.functional as F


def dpo_step(actor, reference, optimizer, ids, mask, *, beta=.1):
    """Run one optimizer update and return the detached scalar pre-step loss.

    Causal models return [batch,L,V]. ids and bool response mask are
    [B,2,L] (chosen first, rejected second). Each row starts with
    unscored prompt tokens and contains a nonempty response. Ignore padding.
    Sum shifted response log-probs per sequence. Apply mean DPO loss
    with beta scaling the policy minus frozen reference preference margin.
    Clear stale gradients before backward.

    Teacher-force the recorded sequences in a batched causal forward.
    Position i predicts token i+1; apply the mask to targets, not inputs.
    Do not generate new answers.

    Models may emit fp16/bf16. Compute probabilities, scores and losses
    in float32. Assume deterministic forwards (dropout disabled).
    """
    optimizer.zero_grad(set_to_none=True)

    def margin(model):
        flat = ids.flatten(0, 1)
        valid = mask.flatten(0, 1)[:, 1:]
        logits = model(flat[:, :-1]).masked_fill(~valid[..., None], 0).float()
        lp = logits.log_softmax(-1).gather(-1, flat[:, 1:, None]).squeeze(-1)
        scores = lp.masked_fill(~valid, 0).sum(1).view(-1, 2)
        return scores[:, 0] - scores[:, 1]

    with torch.no_grad():
        baseline = margin(reference)
    loss = -F.logsigmoid(beta * (margin(actor) - baseline)).mean()
    loss.backward()
    optimizer.step()
    return loss.detach()
