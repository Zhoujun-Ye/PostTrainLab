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
    raise NotImplementedError("TODO 28: implement the entire update")
