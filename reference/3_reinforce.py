def reinforce_loss(log_probs, response_mask, rewards, baseline=0.0):
    sequence_log_probs = log_probs.masked_fill(~response_mask, 0).sum(dim=-1)
    advantages = rewards.detach() - baseline
    return -(sequence_log_probs * advantages).mean()
