import torch
import torch.nn.functional as F


def response_log_probs(logits, input_ids, response_mask):
    if logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()
    distributions = F.log_softmax(logits[:, :-1], dim=-1)
    selected = distributions.gather(-1, input_ids[:, 1:, None]).squeeze(-1)
    selected = selected.masked_fill(~response_mask[:, 1:], 0)
    return F.pad(selected, (1, 0))
