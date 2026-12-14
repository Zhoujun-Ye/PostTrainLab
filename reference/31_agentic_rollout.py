from exercises._agentic_types import Rollout, Turn


def collect_rollout(env, policy, max_turns):
    if max_turns < 1:
        raise ValueError("Expected a positive turn budget")
    initial = env.reset()
    history = [initial]
    turns = []
    for _ in range(max_turns):
        action = policy(tuple(history))
        observation, reward, terminated, truncated = env.step(action)
        turns.append(Turn(action, observation, reward))
        if terminated or truncated:
            return Rollout(initial, tuple(turns), terminated, truncated and not terminated)
        history.extend((action, observation))
    return Rollout(initial, tuple(turns), False, True)


def action_mask(roles):
    return roles == 1
