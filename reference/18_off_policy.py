from importlib import import_module

from ._objectives import clipped_gain

token_tis_weights = import_module(".17_rollout_correction", __package__).token_tis_weights


def log_ratio_parts(new, old, rollout, mask):
    lag = (new - old.detach()).masked_fill(~mask, 0)
    engine = (old.detach() - rollout.detach()).masked_fill(~mask, 0)
    return lag, engine


def corrected_ppo_loss(new, old, rollout, mask, advantages, clip_eps, cap):
    if not mask.any():
        return new[mask].sum()
    lag, _ = log_ratio_parts(new, old, rollout, mask)
    weights = token_tis_weights(old, rollout, mask, cap)
    gain = clipped_gain(lag[mask], advantages.detach()[mask], clip_eps, clip_eps)
    return -(weights[mask] * gain).mean()
