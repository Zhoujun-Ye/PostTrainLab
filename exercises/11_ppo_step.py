"""11. One on-policy PPO iteration in a fixed-horizon token environment."""
from typing import Callable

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
    raise NotImplementedError("TODO 11: autoregressive PPO iteration")
