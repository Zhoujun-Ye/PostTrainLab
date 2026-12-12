import math

import torch


@torch.no_grad()
def token_tis_weights(old, rollout, mask, cap):
    log_ratio = (old - rollout).masked_fill(~mask, 0)
    return log_ratio.clamp(max=math.log(cap)).exp().masked_fill(~mask, 0)
