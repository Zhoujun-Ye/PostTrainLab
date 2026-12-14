"""15. Compare GRPO, RLOO and REINFORCE++ without a critic."""
import torch
from torch import Tensor


def group_advantages(rewards: Tensor, std_eps: float = 1e-6) -> Tensor:
    """Return detached [B, G] standardized rewards, one group per prompt.

    Use population standard deviation and add std_eps to the denominator.
    Equal-reward or singleton groups must give finite exact zeros.
    """
    mean = rewards.mean(dim=1, keepdim=True)
    std = rewards.std(dim=1, keepdim=True, unbiased=False)
    centered = rewards - mean

    advantages = centered / (std + std_eps)
    return advantages.detach()


def grpo_loss(new_log_probs: Tensor, old_log_probs: Tensor, response_mask: Tensor, advantages: Tensor,
              clip_eps: float) -> Tensor:
    """Return the masked token-level clipped actor loss, without KL.

    Log-probs and the bool response_mask are [B, G, T]; advantages is [B, G].
    Every response has at least one valid token. Apply the PPO pessimistic
    clipped surrogate per valid token, then average within each response before
    averaging across responses. Only new_log_probs receives gradients.
    """
    old_log_probs = old_log_probs.detach() # [B, G, T]
    advantages = advantages.detach() # [B, G]

    log_ratio = new_log_probs - old_log_probs
    ratio = torch.exp(log_ratio)

    unclipped = ratio * advantages.unsqueeze(-1) # [B, G, T]
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    clipped = clipped_ratio * advantages.unsqueeze(-1) # [B, G, T]

    surrogate = torch.minimum(unclipped, clipped) # [B, G, T]
    token_loss = surrogate * response_mask # [B, G, T]

    per_response_loss = token_loss.sum(dim=-1) / response_mask.sum(dim=-1) # [B, G]

    return -per_response_loss.mean() # Return negative for gradient descent


def rloo_advantages(rewards: Tensor) -> Tensor:
    """Return detached [B, G] rewards minus the mean of the other responses.

    Each row is a prompt group. Require G >= 2 (otherwise raise ValueError).
    Do not divide by a standard deviation.
    """
    G = rewards.shape[1]

    if G < 2:
        raise ValueError("Group size must be at least 2")

    group_sum = rewards.sum(dim=-1, keepdim=True) # [B, 1]
    baseline = (group_sum - rewards) / (G - 1)
    advantages = rewards - baseline

    return advantages.detach()


def rloo_loss(log_probs: Tensor, response_mask: Tensor, advantages: Tensor) -> Tensor:
    """Return the on-policy sequence-level policy-gradient loss.

    Log-probs and bool mask are [B, G, T]; advantages are [B, G]. Sum the
    valid token log-probs per response, multiply by the fixed advantage,
    then take the negative mean over responses. No ratio or clipping.
    """
    masked_log_probs = log_probs * response_mask # [B, G, T]
    sequence_log_probs = masked_log_probs.sum(dim=-1) # [B, G]
    weighted_log_probs = sequence_log_probs * advantages.detach() # [B, G]

    return -weighted_log_probs.mean() # Return negative for gradient descent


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
    masked_rewards = torch.where(response_mask, token_rewards, torch.zero_like(token_rewards)) # [B, G, T]
    returns = torch.flip(torch.cumsum(torch.flip(masked_rewards, dim=[-1]), dim=-1), dim=[-1]) # [B, G, T]

    valid_returns = returns[response_mask] # [N]
    mean = valid_returns.mean()
    std = valid_returns.std(unbiased=False)
    advantages = (returns - mean) / (std + std_eps)

    advantages = torch.where(response_mask, advantages, torch.zeros_like(advantages)) # [B, G, T]
    return advantages.detach()


def reinforce_plus_plus_loss(new_log_probs: Tensor, old_log_probs: Tensor, response_mask: Tensor,
                             advantages: Tensor, clip_eps: float) -> Tensor:
    """Use the same clipped actor loss as GRPO, but with [B, G, T] advantages.

    Average valid tokens within each response, then average across responses.
    Every response has at least one valid token. Only new_log_probs receives
    gradients. Do not add a separate KL term to the actor loss.
    """
    raise NotImplementedError("TODO 15f: REINFORCE++ clipped actor loss")


def reinforce_plus_plus_baseline_advantages(rewards: Tensor, std_eps: float = 1e-6) -> Tensor:
    """Return detached [B, G] REINFORCE++-Baseline response advantages.

    Center rewards within each prompt group, then standardize over all B*G
    centered rewards with population std + std_eps. Require G >= 2 (otherwise
    raise ValueError). This exercise covers the advantage estimator only.
    """
    raise NotImplementedError("TODO 15g: group centering with global normalization")


def binary_advantages(passed: Tensor) -> Tensor:
    """Return float32 [B,G] analytic GRPO advantages for binary bool outcomes.

    Use pass counts only, population std, no epsilon. Return exact zeros
    for homogeneous groups. Inspect the weight of a lone (possibly false)
    pass as G grows.
    """
    raise NotImplementedError("TODO 15h: binary GRPO closed form")
