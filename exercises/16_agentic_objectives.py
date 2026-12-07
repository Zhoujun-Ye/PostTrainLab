"""16. Observation-masked turn-level GSPO."""

from torch import Tensor


def turn_gspo_loss(new: Tensor, old: Tensor, action_mask: Tensor, turn_ids: Tensor,
                   advantages: Tensor, clip_eps: float) -> Tensor:
    """Return the equally weighted loss over nonempty action turns.

    Tokens use [B, T] log-probs, bool mask and integer turn_ids. At every
    action token, its ID indexes advantages [B, K]. Non-actions may use -1.
    Each turn gets one length-normalized ratio and one PPO clip decision.
    Empty turns do not enter the mean. An all-empty batch gives a differentiable
    zero. Only new receives gradients. This is a turn-level exercise variant.
    """
    raise NotImplementedError("TODO 15: turn-level GSPO")
