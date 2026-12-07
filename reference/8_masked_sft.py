import torch
import torch.nn.functional as F


def masked_sft_loss(logits, labels, ignore_index=-100):
    targets = labels[:, 1:]
    mask = targets != ignore_index
    valid_logits = logits[:, :-1][mask]
    if not valid_logits.numel():
        return valid_logits.sum()
    if valid_logits.dtype in (torch.float16, torch.bfloat16):
        valid_logits = valid_logits.float()
    return F.cross_entropy(valid_logits, targets[mask])
