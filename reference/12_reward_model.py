import torch.nn.functional as F


def pairwise_reward_loss(chosen, rejected, margin=None):
    gap = chosen - rejected
    if margin is not None:
        gap = gap - margin.detach()
    return -F.logsigmoid(gap).mean()
