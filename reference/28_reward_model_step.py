"""28. Standalone reward_model update. Do not import other exercises."""

import torch
import torch.nn.functional as F


def reward_model_step(model, optimizer, ids, mask):
    """Fit one Bradley-Terry batch, returning detached (scores, loss).

    ids and bool response mask [B,2,L] contain chosen then rejected
    sequences with nonempty responses. Model returns [2B,L,1] scalar
    rewards. Read the last valid response token itself (no shift).
    Minimize mean negative log sigmoid of chosen minus rejected.
    Clear gradients before backward. Return pre-step [B,2] and scalar.

    Models may emit fp16/bf16. Compute probabilities, scores and losses
    in float32. Assume deterministic forwards (dropout disabled).
    """
    optimizer.zero_grad(set_to_none=True)
    values = model(ids.flatten(0, 1)).float().reshape_as(ids)
    positions = torch.arange(ids.size(-1), device=ids.device)
    last = positions.masked_fill(~mask, -1).amax(-1, keepdim=True)
    scores = values.gather(-1, last).squeeze(-1)
    loss = -F.logsigmoid(scores[:, 0] - scores[:, 1]).mean()
    loss.backward()
    optimizer.step()
    return scores.detach(), loss.detach()
