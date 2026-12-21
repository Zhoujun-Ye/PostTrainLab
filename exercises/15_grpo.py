"""15. Compare GRPO, RLOO and REINFORCE++ without a critic."""
import torch
from torch import Tensor


def group_advantages(rewards: Tensor, std_eps: float = 1e-6) -> Tensor:
    """Return detached [B, G] standardized rewards, one group per prompt.

    Use population standard deviation and add std_eps to the denominator.
    Equal-reward or singleton groups must give finite exact zeros.
    """
    raise NotImplementedError("TODO 15: group_advantages")


def grpo_loss(new_log_probs: Tensor, old_log_probs: Tensor, response_mask: Tensor, advantages: Tensor,
              clip_eps: float) -> Tensor:
    """Return the masked token-level clipped actor loss, without KL.

    Log-probs and the bool response_mask are [B, G, T]; advantages is [B, G].
    Every response has at least one valid token. Apply the PPO pessimistic
    clipped surrogate per valid token, then average within each response before
    averaging across responses. Only new_log_probs receives gradients.
    """
    raise NotImplementedError("TODO 15: grpo_loss")


def rloo_advantages(rewards: Tensor) -> Tensor:
    """Return detached [B, G] rewards minus the mean of the other responses.

    Each row is a prompt group. Require G >= 2 (otherwise raise ValueError).
    Do not divide by a standard deviation.
    """
    raise NotImplementedError("TODO 15: rloo_advantages")


def rloo_loss(log_probs: Tensor, response_mask: Tensor, advantages: Tensor) -> Tensor:
    """Return the on-policy sequence-level policy-gradient loss.

    Log-probs and bool mask are [B, G, T]; advantages are [B, G]. Sum the
    valid token log-probs per response, multiply by the fixed advantage,
    then take the negative mean over responses. No ratio or clipping.
    """
    raise NotImplementedError("TODO 15: rloo_loss")


def reinforce_plus_plus_advantages(token_rewards: Tensor, response_mask: Tensor,
                                  std_eps: float = 1e-6) -> Tensor:
    """Return detached [B, G, T] advantages from shaped token rewards.

    Inputs are [B, G, T] with bool mask and at least one valid token per
    response. Use undiscounted reward-to-go within each response, ignoring
    masked rewards. To use exercise 10, flatten B and G for reward shaping
    (per-token k1 penalty and score on the last valid token), then reshape.

    Standardize across all valid tokens with population std + std_eps.
    Return exact zeros at masked positions and for constant valid returns.
    No group centering; G can be 1.
    """
    raise NotImplementedError("TODO 15: reinforce_plus_plus_advantages")


def reinforce_plus_plus_loss(new_log_probs: Tensor, old_log_probs: Tensor, response_mask: Tensor,
                             advantages: Tensor, clip_eps: float) -> Tensor:
    """Use the same clipped actor loss as GRPO, but with [B, G, T] advantages.

    Average valid tokens within each response, then average across responses.
    Every response has at least one valid token. Only new_log_probs receives
    gradients. Do not add a separate KL term to the actor loss.
    """
    raise NotImplementedError("TODO 15: reinforce_plus_plus_loss")



def reinforce_plus_plus_baseline_advantages(rewards: Tensor, std_eps: float = 1e-6) -> Tensor:
    """Return detached [B, G] REINFORCE++-Baseline response advantages.

    Center rewards within each prompt group, then standardize over all B*G
    centered rewards with population std + std_eps. Require G >= 2 (otherwise
    raise ValueError). Use the resulting advantages in the loss below.
    """
    raise NotImplementedError("TODO 15: reinforce_plus_plus_baseline_advantages")


def reinforce_plus_plus_baseline_loss(new_log_probs: Tensor, old_log_probs: Tensor,
                                      ref_log_probs: Tensor, response_mask: Tensor,
                                      advantages: Tensor, clip_eps: float, beta: float) -> Tensor:
    """REINFORCE++ with baseline, Eq. 8. Minimize negative clipped gain
    plus beta * 0.5 * (new - ref)^2, not a KL-shaped reward. Use [B,G]
    advantages and [B,G,T] token inputs. Average valid tokens per response
    then responses. Every response is nonempty. Only new receives gradients.
    """
    raise NotImplementedError("TODO 15: reinforce_plus_plus_baseline_loss")
