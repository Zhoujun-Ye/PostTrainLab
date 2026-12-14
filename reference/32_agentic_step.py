"""32. Standalone agentic update. Do not import other exercises."""

import torch
import torch.nn.functional as F


def agentic_step(actor, optimizer, env, generator, *, max_turns, gamma=1.):
    """Run one multi-turn REINFORCE episode in a provided CPU environment.

    Reset once to obtain one observation id. At each turn feed the full
    alternating observation/action history [1,L] to the causal actor
    ([1,L,V] logits). Sample one action with torch.multinomial(probs, 1,
    generator=generator). env.step(int_action) returns (observation_id,
    reward, terminated, truncated). Include final observation. Stop on
    either flag or after max_turns actions, whichever comes first.
    Raise ValueError for max_turns < 1. Action 0 is ordinary, not EOS.
    Use zero bootstrap even at truncation. Minimize negative sum of
    action log-probs times discounted reward-to-go; never score observations.
    Clear gradients before backward and update once. Return detached
    (history [1,2K+1], returns [K], scalar pre-step loss) for K turns.

    Collect the episode without gradients. Then teacher-force the entire
    fixed history in one differentiable forward. Observations condition
    later actions but are never training targets.

    Models may emit fp16/bf16. Compute probabilities, scores and losses
    in float32. Assume deterministic forwards (dropout disabled).
    """
    if max_turns < 1:
        raise ValueError("Expected a positive turn budget")
    history = torch.tensor([[env.reset()]])
    rewards = []
    with torch.no_grad():
        for _ in range(max_turns):
            probs = actor(history)[:, -1].float().softmax(-1)
            action = torch.multinomial(probs, 1, generator=generator).item()
            obs, reward, done, truncated = env.step(action)
            history = torch.cat((history, torch.tensor([[action, obs]])), dim=1)
            rewards.append(reward)
            if done or truncated:
                break
    optimizer.zero_grad(set_to_none=True)
    logits = actor(history[:, :-1])[0, ::2].float()
    logp = logits.log_softmax(-1).gather(1, history[0, 1::2, None]).squeeze(1)
    returns = logp.new_empty(len(rewards))
    future = 0.
    for i in reversed(range(len(rewards))):
        future = rewards[i] + gamma * future
        returns[i] = future
    loss = -(logp * returns).sum()
    loss.backward()
    optimizer.step()
    return history, returns, loss.detach()
