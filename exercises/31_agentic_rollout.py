"""31. Collect a multi-turn rollout and mark policy-generated tokens."""

from torch import Tensor

from exercises._agentic_types import Environment, Policy, Rollout


def collect_rollout(env: Environment, policy: Policy, max_turns: int) -> Rollout:
    """Use the provided in-memory environment and policy, never external tools.

    Raise ValueError before reset for max_turns < 1. Otherwise reset once.
    Pass the full immutable history (initial
    observation, then action/observation pairs) to policy at each turn.
    env.step returns observation, reward, terminated, truncated. Keep the final
    transition; stop on either flag or budget. A real terminal takes priority.
    Budget exhaustion without termination is truncation, not termination.
    """
    raise NotImplementedError("TODO 31a: multi-turn rollout")


def action_mask(roles: Tensor) -> Tensor:
    """Return bool [B, T] for role IDs 1=sampled action (including sampled EOS).

    Role IDs 0=prompt/control, 2=tool observation and 3=padding do not train.
    """
    raise NotImplementedError("TODO 31b: observation/action mask")
