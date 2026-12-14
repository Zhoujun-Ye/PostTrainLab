"""21. Standalone dapo update. Do not import other exercises."""

import math

import torch
import torch.nn.functional as F


def dapo_step(actor, optimizer, prompt_ids, verify, generator, *,
              group_size, max_new_tokens, temperature=1., epochs=2, eps_low=.2, eps_high=.28,
              reserve=(), length_window=0):
    """Implement an independent rollout and update from scratch.

    Repeat each unpadded prompt [B,P] G=group_size times (G>=2).
    Deterministic causal models map ids to logits [B*G,L,V]. Draw T
    (max_new_tokens) times using torch.multinomial(probs, 1, generator=generator)
    in prompt-major order, including rows already finished. Include EOS 0
    but mask subsequent draws. Call verify(ids, mask) once on [B,G,T]
    responses for detached float scores [B,G]. Freeze rollout statistics.
    Standardize scores per prompt (population std + 1e-6).
    For each epoch use frozen responses and asymmetric PPO token
    clipping [1-eps_low,1+eps_high]. Average over valid tokens of
    nonconstant groups only. If length_window W is in [1,T], add
    clamp((T-W-valid_length)/W, -1, 0) before filtering and scaling.
    Zero disables the penalty; reject other values.

    Fill rejected slots in order from a finite reserve of (prompts,
    verifier) batches with the same P. Sample each batch once, only
    until B groups survive or the reserve runs out. Keep original
    rejected rows with zero advantages for any unfilled slots. Return
    the resulting prompts under prompt_ids. Skip all optimizer steps
    if none survive. Never regenerate between training epochs.
    Clear gradients before each backward. Return a dict of detached ids,
    mask, old_log_probs, advantages (all [B,G,T], zeros outside mask
    except ids), losses (1-D pre-step scalars, one per update).
    Raise ValueError for G<2 or nonpositive horizon/update count.

    Sample autoregressively without gradients. For each update, teacher-force
    the fixed prompt + sampled response in one differentiable batched
    forward. Position P-1+t predicts response token t. Preserve the full
    prefix; do not resample or backpropagate through generation.
    Keep old log-probs fixed at generation time, before any updates.
    Reject nonfinite used verifier scores with ValueError before updating.

    Models may emit fp16/bf16. Compute probabilities, scores and losses
    in float32. Assume deterministic forwards (dropout disabled).
    Require finite temperature > 0. Divide policy logits by temperature
    for sampling AND replay.
    """
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Expected positive finite temperature")
    if group_size < 2 or max_new_tokens < 1 or epochs < 1:
        raise ValueError("Invalid rollout or update count")
    if not 0 <= length_window <= max_new_tokens:
        raise ValueError("Invalid penalty window")
    batch, length = prompt_ids.shape

    def selected(model):
        logits = model(seq[:, :-1])[:, length - 1:].float() / temperature
        index = ids.reshape(-1, max_new_tokens, 1)
        logits = logits.masked_fill(~mask.flatten(0, 1)[..., None], 0)
        lp = logits.log_softmax(-1).gather(-1, index)
        return lp.reshape_as(ids).masked_fill(~mask, 0)

    def collect(prompts, verifier):
        seq = prompts.repeat_interleave(group_size, dim=0)
        sampled_logp = []
        for _ in range(max_new_tokens):
            logits = actor(seq)[:, -1].float() / temperature
            probs = logits.softmax(-1)
            draw = torch.multinomial(probs, 1, generator=generator)
            sampled_logp.append(logits.log_softmax(-1).gather(1, draw))
            seq = torch.cat((seq, draw), dim=1)
        ids = seq[:, length:].reshape(len(prompts), group_size, max_new_tokens)
        mask = F.pad(ids[..., :-1].eq(0).cumsum(-1), (1, 0)).eq(0)
        old = torch.cat(sampled_logp, dim=1).reshape_as(ids).masked_fill(~mask, 0)
        scores = verifier(ids, mask).detach().float()
        if not torch.isfinite(scores).all():
            raise ValueError("Nonfinite verifier score")
        if length_window:
            penalty = (max_new_tokens - length_window - mask.sum(-1)) / length_window
            scores = scores + penalty.clamp(-1, 0)
        return ids, mask, old, scores

    with torch.no_grad():
        prompt_ids = prompt_ids.clone()
        ids, mask, old, scores = (x.clone() for x in collect(prompt_ids, verify))
        batches = iter(reserve)
        while (scores.amax(1) == scores.amin(1)).any():
            item = next(batches, None)
            if item is None:
                break
            prompts, verifier = item
            extra = collect(prompts, verifier)
            candidates = extra[-1]
            slots = (scores.amax(1) == scores.amin(1)).nonzero().flatten()
            keep = (candidates.amax(1) != candidates.amin(1)).nonzero().flatten()[:len(slots)]
            for dest, src in zip((prompt_ids, ids, mask, old, scores), (prompts, *extra)):
                dest[slots[:len(keep)]] = src[keep]

        seq = torch.cat((prompt_ids.repeat_interleave(group_size, 0), ids.flatten(0, 1)), 1)
        std, mean = torch.std_mean(scores, dim=1, correction=0, keepdim=True)
        credit = ((scores - mean) / (std + 1e-6)).unsqueeze(-1)
        active = mask & (scores.amax(1) != scores.amin(1))[:, None, None]
        advantages = credit.expand_as(old).masked_fill(~mask, 0)

    losses = []
    for _ in range(epochs if active.any() else 0):
        optimizer.zero_grad(set_to_none=True)
        new = selected(actor)
        ratio = (new - old).exp()
        clipped = ratio.clamp(1 - eps_low, 1 + eps_high)
        gain = torch.minimum(ratio * advantages, clipped * advantages)
        loss = -gain[active].mean()
        losses.append(loss.detach())
        loss.backward()
        optimizer.step()
    return dict(prompt_ids=prompt_ids, ids=ids, mask=mask, old_log_probs=old, advantages=advantages,
                losses=torch.stack(losses) if losses else old.new_empty(0))
