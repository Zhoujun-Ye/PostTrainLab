"""9. One on-policy PPO iteration in a fixed-horizon token environment."""
from typing import Callable

from torch import Generator, Tensor, nn
from torch.optim import Optimizer


def ppo_step(actor: nn.Module, critic: nn.Module, reference: nn.Module, optimizer: Optimizer,
             states: Tensor, verify: Callable[[Tensor, Tensor], Tensor], generator: Generator,
             *, epochs: int = 2, beta: float = .1, gamma: float = 1., lam: float = .95,
             clip_eps: float = .2, value_coef: float = .5, entropy_coef: float = .01) -> dict[str, Tensor]:
    """Run one rollout and epochs >= 1 full-batch updates on the same data.

    states [B,T,D] are exogenous features, with no model dependence on
    earlier actions. Deterministic actor and fixed reference map them to
    aligned logits [B,T,V], critic to [B,T,1]. Optimizer owns actor+critic.
    Draw one token per flattened row with torch.multinomial and generator.
    Include the first EOS (ID 0); mask later draws. The horizon also ends
    the episode. Call verify(ids, mask) once for terminal scores [B].

    Snapshot old selected log-probs and values. Apply sampled k1 reward KL,
    then GAE with zero terminal bootstrap. Zero padding in all returned
    rollout fields except ids. Whiten actor advantages across valid tokens
    (population std + 1e-8); use raw advantages for frozen critic targets.
    Minimize PPO policy loss + value_coef * clipped value loss (including
    1/2) - entropy_coef * full entropy. Zero gradients before each backward.
    Return detached [B,T] ids, mask, old_log_probs, rewards, advantages
    (whitened), targets, and [epochs] pre-step losses under those keys.

    Reuse exercises 4, 7, 8 via importlib.import_module, e.g.
    import_module(".04_gae", __package__).gae. Do not shift aligned logits.
    """
    raise NotImplementedError("TODO 9: rollout, frozen targets and PPO epochs")
