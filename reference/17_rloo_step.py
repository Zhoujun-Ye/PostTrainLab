"""17. Standalone RLOO update. Do not import other exercises."""

import math

import torch
import torch.nn.functional as F


def rloo_step(actor, optimizer, prompt_ids, verify, generator, *,
              group_size, max_new_tokens, temperature=1.):
    """Collect one rollout batch and perform exactly one optimizer step.

    Repeat each row of unpadded prompt_ids [B,P] G=group_size times (G>=2).
    Deterministic causal models map ids to logits [B*G,L,V]. Draw T
    (max_new_tokens) times using torch.multinomial(probs, 1, generator=generator)
    in prompt-major order, including rows already finished. Include EOS 0
    but mask subsequent draws. Call verify(ids, mask) once on [B,G,T]
    responses for detached float scores [B,G]. Freeze rollout statistics.
    For each response, subtract the mean score of the other G-1
    responses to get its advantage. Minimize the negative mean over
    B*G responses of advantage times summed valid token log-probability.
    Broadcast each response advantage over its valid tokens.

    Clear gradients before backward. Return a dict of detached tensors:
    ids (responses only), mask (bool), old_log_probs and advantages
    have shape [B,G,T]; zero masked entries except in ids.
    loss is the detached scalar before the optimizer step.
    Raise ValueError if group_size < 2 or max_new_tokens < 1.

    Sample autoregressively without gradients. Then teacher-force
    the fixed prompt + sampled response in one differentiable batched
    forward. Position P-1+t predicts response token t. Preserve the full
    prefix; do not resample or backpropagate through generation.
    Keep old log-probs fixed at generation time, before any updates.
    Reject nonfinite used verifier scores with ValueError before updating.

    Models may emit fp16/bf16. Compute probabilities, scores and losses
    in float32. Assume deterministic forwards (dropout disabled).
    Raise ValueError for nonfinite or nonpositive temperature.
    Divide policy logits by temperature for sampling and replay.
    """
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Expected positive finite temperature")
    if group_size < 2 or max_new_tokens < 1:
        raise ValueError("Expected group_size >= 2 and positive max_new_tokens")
    batch, length = prompt_ids.shape

    def selected(model):
        logits = model(seq[:, :-1])[:, length - 1:].float() / temperature
        index = ids.reshape(-1, max_new_tokens, 1)
        logits = logits.masked_fill(~mask.flatten(0, 1)[..., None], 0)
        lp = logits.log_softmax(-1).gather(-1, index)
        return lp.reshape_as(ids).masked_fill(~mask, 0)

    with torch.no_grad():
        seq = prompt_ids.repeat_interleave(group_size, dim=0)
        sampled_logp = []
        for _ in range(max_new_tokens):
            logits = actor(seq)[:, -1].float() / temperature
            probs = logits.softmax(-1)
            draw = torch.multinomial(probs, 1, generator=generator)
            sampled_logp.append(logits.log_softmax(-1).gather(1, draw))
            seq = torch.cat((seq, draw), dim=1)
        ids = seq[:, length:].reshape(batch, group_size, max_new_tokens)
        mask = F.pad(ids[..., :-1].eq(0).cumsum(-1), (1, 0)).eq(0)
        old = torch.cat(sampled_logp, dim=1).reshape_as(ids).masked_fill(~mask, 0)
        scores = verify(ids, mask).detach().float()
        if not torch.isfinite(scores).all():
            raise ValueError("Nonfinite verifier score")
        _, mean = torch.std_mean(scores, dim=1, correction=0, keepdim=True)
        centered = scores - mean
        credit = (centered * group_size / (group_size - 1)).unsqueeze(-1)
        advantages = credit.expand_as(old).masked_fill(~mask, 0)

    optimizer.zero_grad(set_to_none=True)
    new = selected(actor)
    loss = -(new * advantages).sum(-1).mean()
    loss.backward()
    optimizer.step()
    return {
        "ids": ids,
        "mask": mask,
        "old_log_probs": old,
        "advantages": advantages,
        "loss": loss.detach(),
    }
