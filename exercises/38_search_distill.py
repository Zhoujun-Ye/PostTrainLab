"""38. Search, verify, distill, then evaluate the same policy without search."""
from torch import Tensor, Generator, nn
from torch.optim import Optimizer


def verified_loss(logits: Tensor, candidates: Tensor, accepted: Tensor) -> Tensor:
    """[B,V] logits, [B,K] sampled answer IDs and bool verifier decisions.

    Mean negative log probability over accepted samples (including duplicates)
    per solved prompt, then mean over solved prompts. No successes -> a
    differentiable zero. Only the policy logits receive gradients.
    """
    raise NotImplementedError("TODO 38a: distill successful samples")


def search_distill_round(policy: nn.Module, optimizer: Optimizer, features: Tensor,
                         verifier: Tensor, truth: Tensor, train: Tensor, heldout: Tensor,
                         k: int, generator: Generator) -> dict[str, Tensor]:
    """One iteration with a deterministic categorical policy [N,D] -> [N,V].

    features [N,D], bool verifier and independent truth tables [N,V].
    train and heldout are disjoint nonempty bool [N] splits; reject overlap,
    empty splits or k < 1. Draw [B,k] answers for B training prompts with
    torch.multinomial (replacement=True). Use only train verifier decisions
    to distill. Search under no_grad. If any answer passes, recompute
    train logits with gradients for imitation of the fixed candidates. Clear gradients; skip optimizer.step entirely if no success.

    Return detached candidates, accepted, scalar loss, train coverage (any
    verifier pass, averaged over prompts), and before/after: exact held-out
    Pass@1 under the policy using truth, WITHOUT search. Never use held-out
    results for training or checkpoint selection.
    """
    raise NotImplementedError("TODO 38b: search gain vs weight transfer")
