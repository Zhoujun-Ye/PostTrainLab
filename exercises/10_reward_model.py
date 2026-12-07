"""10. Bradley-Terry pairwise reward-model loss."""

from torch import Tensor


def pairwise_reward_loss(chosen: Tensor, rejected: Tensor, margin: Tensor | None = None) -> Tensor:
    """Return the mean negative log likelihood of the observed preferences.

    chosen and rejected are scalar scores per pair, both [B]. The optional
    fixed margin [B] raises the required score gap; treat None as zero.
    Keep the loss finite for large finite score gaps. Only the scores receive
    gradients, not the margin. No score-centering term in this exercise.
    """
    raise NotImplementedError("TODO 10: pairwise reward-model loss")
