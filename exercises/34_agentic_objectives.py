"""34. Turn-level GSPO and fault-aware multi-turn DAPO."""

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
    raise NotImplementedError("TODO 34: turn-level GSPO")


def mt_dapo_loss(new: Tensor, old: Tensor, action_mask: Tensor, turn_ids: Tensor,
                 outcomes: Tensor, faults: Tensor, gamma: float, eps_low: float, eps_high: float) -> Tensor:
    """Token-mean clipped loss on [B,G,T] transcripts, only new gets gradients.

    outcomes [B,G] are scalar rewards, faults [B,G] marks infrastructure
    failures only. Keep ordinary budget failures. Center outcomes within
    each prompt after removing faults, skip groups without outcome contrast.
    Multiply credit by gamma ** (last_turn - turn) using zero-based action
    turn_ids. Ignore observations (-1). Each nonfault row has actions.
    Use asymmetric DAPO clipping; no active tokens means differentiable zero.
    """
    raise NotImplementedError("TODO 34b: fault-aware multi-turn DAPO")
