"""11. One on-policy PPO iteration in a fixed-horizon token environment."""
from typing import Callable

import math

import torch
import torch.nn.functional as F
from torch import Generator, Tensor, nn
from torch.optim import Optimizer


def ppo_step(actor: nn.Module, critic: nn.Module, reference: nn.Module, optimizer: Optimizer,
             prompt_ids: Tensor, verify: Callable[[Tensor, Tensor], Tensor], generator: Generator,
             *, max_new_tokens: int, temperature: float = 1., bootstrap_truncated: bool = False,
             epochs: int = 2, beta: float = .1, gamma: float = 1., lam: float = .95,
             clip_eps: float = .2, value_coef: float = .5, entropy_coef: float = .01) -> dict[str, Tensor]:
    """Run one rollout and epochs >= 1 full-batch updates on the same data.

    prompt_ids [B,P] contains equal-length nonempty prompts without padding.
    All models are causal: actor and reference return logits [B,L,V],
    critic returns prefix values [B,L,1]. Optimizer owns actor+critic.
    Sample autoregressively for T = max_new_tokens steps.
    Include the first EOS (ID 0); mask later draws. By default the horizon ends
    the episode. With bootstrap_truncated=True, a response without EOS
    is unfinished: ignore its verifier score and bootstrap from the
    frozen critic AFTER the final token. EOS at the horizon is terminal.
    Call verify(ids, mask) once for scores [B].

    Snapshot old selected log-probs and values. Apply sampled k1 reward KL,
    then GAE with zero terminal bootstrap. Zero padding in all returned
    rollout fields except ids. Whiten actor advantages across valid tokens
    (population std + 1e-8); use raw advantages for frozen critic targets.
    Minimize PPO policy loss + value_coef * clipped value loss (including
    1/2) - entropy_coef * full entropy. Zero gradients before each backward.
    Return detached [B,T] ids, mask, old_log_probs, rewards, advantages
    (whitened), targets, and [epochs] pre-step losses under those keys.

    Draw one token per row per step with torch.multinomial(..., 1,
    generator=generator), even after EOS. ids contains responses only.
    Models are deterministic. Use clip_eps for both policy and value.
    Raise ValueError if max_new_tokens < 1 or epochs < 1.
    Implement from scratch here, without importing earlier solutions.

    Sample autoregressively without gradients. For each update, teacher-force
    the fixed prompt + sampled response in one differentiable batched
    forward. Position P-1+t predicts response token t. Preserve the full
    prefix; do not resample or backpropagate through generation.
    Keep old log-probs fixed at generation time, before any updates.
    Reject nonfinite used verifier scores with ValueError before updating.

    Models may emit fp16/bf16. Compute probabilities, scores and losses
    in float32. Assume deterministic forwards (dropout disabled).
    Raise ValueError for nonfinite or nonpositive temperature.
    Divide policy logits by temperature for sampling and replay (reference too).
    """
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Expected positive finite temperature")
    if epochs < 1 or max_new_tokens < 1:
        raise ValueError("Expected positive epochs and horizon")

    # Position P-1 predicts the first response token and values its prefix.
    start = prompt_ids.size(1) - 1

    def selected(logits):
        logits = logits.masked_fill(~mask[..., None], 0)
        return logits.log_softmax(-1).gather(-1, ids[..., None]).squeeze(-1).masked_fill(~mask, 0)

    with torch.no_grad():
        seq = prompt_ids
        sampled_logp = []
        for _ in range(max_new_tokens):
            logits = actor(seq)[:, -1].float() / temperature
            probs = logits.softmax(-1)
            token = torch.multinomial(probs, 1, generator=generator)
            sampled_logp.append(logits.log_softmax(-1).gather(1, token))
            seq = torch.cat((seq, token), dim=1)
        ids = seq[:, start + 1:]
        mask = F.pad(ids[:, :-1].eq(0).cumsum(1), (1, 0)).eq(0)
        inputs = seq[:, :-1]
        old = torch.cat(sampled_logp, dim=1).reshape_as(ids).masked_fill(~mask, 0)
        ref = selected(reference(inputs)[:, start:].float() / temperature)
        snapshot = critic(seq)[:, start:, 0].float()
        values = snapshot[:, :-1].masked_fill(~mask, 0)
        truncated = ~ids.eq(0).any(1) & bootstrap_truncated
        scores = verify(ids, mask).float().masked_fill(truncated, 0)
        if not torch.isfinite(scores).all():
            raise ValueError("Nonfinite verifier score")
        rewards = -beta * (old - ref)
        rewards.scatter_add_(1, mask.sum(1, keepdim=True) - 1, scores[:, None])

        raw = torch.zeros_like(values)
        next_value = snapshot[:, -1].masked_fill(~truncated, 0)
        trace = 0.
        for t in reversed(range(max_new_tokens)):
            delta = rewards[:, t] + gamma * next_value - values[:, t]
            trace = delta + gamma * lam * trace
            raw[:, t] = trace
            next_value = values[:, t]
        targets = values + raw
        std, mean = torch.std_mean(raw[mask], correction=0)
        advantages = ((raw - mean) / (std + 1e-8)).masked_fill(~mask, 0)

    losses = []
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        logits = actor(inputs)[:, start:].float() / temperature
        ratio = (selected(logits)[mask] - old[mask]).exp()
        credit = advantages[mask]
        policy = -torch.minimum(ratio * credit, ratio.clamp(1-clip_eps, 1+clip_eps) * credit).mean()
        current = critic(inputs)[:, start:, 0].float()[mask]
        clipped = values[mask] + (current - values[mask]).clamp(-clip_eps, clip_eps)
        value = .5 * torch.maximum((current - targets[mask]).square(),
                                   (clipped - targets[mask]).square()).mean()
        logp = logits[mask].log_softmax(-1)
        entropy = -(logp.exp() * logp.masked_fill(logp.isneginf(), 0)).sum(-1).mean()
        loss = policy + value_coef * value - entropy_coef * entropy
        losses.append(loss.detach())
        loss.backward()
        optimizer.step()
    return dict(ids=ids, mask=mask, old_log_probs=old, rewards=rewards,
                advantages=advantages, targets=targets, losses=torch.stack(losses))
