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
    raise NotImplementedError("TODO 32: implement the entire update")
