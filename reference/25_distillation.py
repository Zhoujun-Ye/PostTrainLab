import torch


def opd_reverse_kl(student_logits, teacher_logits, mask):
    student = student_logits[mask].log_softmax(-1)
    teacher = teacher_logits.detach()[mask].log_softmax(-1)
    return (student.exp() * (student - teacher)).sum(-1).mean()


@torch.no_grad()
def mopd_token_advantages(old, teacher, teacher_ids, mask):
    rows = torch.arange(old.size(0), device=old.device)
    chosen_teacher = teacher[rows, teacher_ids]
    return opd_token_advantages(old, chosen_teacher, mask)


@torch.no_grad()
def opd_token_advantages(old, teacher, mask):
    return (teacher - old).masked_fill(~mask, 0)


@torch.no_grad()
def opd_sequence_advantages(old, teacher, mask):
    gaps = opd_token_advantages(old, teacher, mask)
    return gaps.flip(-1).cumsum(-1).flip(-1).masked_fill(~mask, 0)


@torch.no_grad()
def hybrid_advantages(outcome, local, mask, weight):
    return (outcome[:, None] + weight * local).masked_fill(~mask, 0)
