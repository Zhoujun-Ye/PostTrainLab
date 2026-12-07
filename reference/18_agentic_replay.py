def rft_loss(log_probs, action_mask, verified):
    kept = verified & action_mask.any(-1)
    valid = action_mask[kept]
    logs = log_probs[kept].masked_fill(~valid, 0)
    if not logs.numel():
        return logs.sum()
    return -(logs.sum(-1) / valid.sum(-1)).mean()


def hybrid_replay_loss(online_loss, replay_log_probs, replay_mask, verified, weight):
    return online_loss + weight * rft_loss(replay_log_probs, replay_mask, verified)
