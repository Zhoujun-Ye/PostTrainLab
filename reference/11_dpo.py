import torch.nn.functional as F


def dpo_loss(policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta):
    policy_gap = policy_chosen - policy_rejected
    reference_gap = ref_chosen.detach() - ref_rejected.detach()
    return -F.logsigmoid(beta * (policy_gap - reference_gap)).mean()
