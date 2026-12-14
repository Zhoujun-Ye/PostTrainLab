"""27. Bradley-Terry pairwise reward-model loss."""

from torch import Tensor


def pairwise_reward_loss(chosen: Tensor, rejected: Tensor, margin: Tensor | None = None) -> Tensor:
    """Return the mean negative log likelihood of the observed preferences.

    chosen and rejected are scalar scores per pair, both [B]. The optional
    fixed margin [B] raises the required score gap; treat None as zero.
    Keep the loss finite for large finite score gaps. Only the scores receive
    gradients, not the margin. No score-centering term in this exercise.
    """
    raise NotImplementedError("TODO 27: pairwise reward-model loss")


def verifier_audit(truth: Tensor, accepted: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Bool [N] audited correctness and verifier decisions, N > 0.

    Return scalar false positive rate among incorrect answers, false negative
    rate among correct answers, and mean proxy reward minus true accuracy.
    Report NaN for a rate with no eligible examples.
    """
    raise NotImplementedError("TODO 27b: verifier errors and reward bias")
