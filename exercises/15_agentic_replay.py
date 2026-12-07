"""15. RFT on verified recoveries and replay as a separate NLL term."""

from torch import Tensor


def rft_loss(log_probs: Tensor, action_mask: Tensor, verified: Tensor) -> Tensor:
    """Return action-token NLL, averaged within each kept trajectory first.

    log_probs and bool action_mask are [B, T]. verified [B] is terminal success.
    Keep successful recoveries, including their actions before tool errors.
    Observations and rejected episodes do not train. Skip empty action rows.
    If no row remains, return a differentiable zero.
    """
    raise NotImplementedError("TODO 18a: verified trajectory RFT")


def hybrid_replay_loss(online_loss: Tensor, replay_log_probs: Tensor, replay_mask: Tensor,
                       verified: Tensor, weight: float) -> Tensor:
    """Add a weighted successful-replay NLL to the precomputed online loss.

    Use the RFT reduction above. Do not put replay into the online group
    or change the supplied online loss. Both policy branches get gradients.
    """
    raise NotImplementedError("TODO 18b: separate replay imitation")
