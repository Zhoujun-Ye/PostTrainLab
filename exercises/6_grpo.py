"""6. Compute group-relative advantages and a token-level GRPO loss."""

from torch import Tensor


def group_advantages(rewards: Tensor, std_eps: float = 1e-6) -> Tensor:
    """Return detached [B, G] standardized rewards, one group per prompt.

    Use population standard deviation and add std_eps to the denominator.
    Equal-reward or singleton groups must give finite exact zeros.
    """
    raise NotImplementedError("TODO 6a: group-relative advantages")


def grpo_loss(new_log_probs: Tensor, old_log_probs: Tensor, response_mask: Tensor, advantages: Tensor,
              clip_eps: float) -> Tensor:
    """Return the masked token-level clipped actor loss, without KL.

    Log-probs and the bool response_mask are [B, G, T]; advantages is [B, G].
    Every response has at least one valid token. Apply the PPO pessimistic
    clipped surrogate per valid token, then average within each response before
    averaging across responses. Only new_log_probs receives gradients.
    """
    raise NotImplementedError("TODO 6b: token-level GRPO loss")
