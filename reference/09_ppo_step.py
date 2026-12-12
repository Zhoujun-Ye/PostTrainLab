from importlib import import_module

import torch
import torch.nn.functional as F

gae = import_module(".04_gae", __package__).gae
ppo = import_module(".07_ppo", __package__)
kl = import_module(".08_kl_estimators", __package__)


def _selected(logits, ids, mask):
    chosen = logits.log_softmax(-1).gather(-1, ids.unsqueeze(-1)).squeeze(-1)
    return chosen.masked_fill(~mask, 0)


@torch.no_grad()
def _rollout(actor, critic, reference, states, verify, generator, beta, gamma, lam):
    logits = actor(states)
    probs = logits.flatten(0, 1).softmax(-1)
    ids = torch.multinomial(probs, 1, generator=generator).view(logits.shape[:2])
    # A position is valid if no EOS precedes it, including EOS itself.
    mask = F.pad(ids[:, :-1].eq(0).cumsum(1), (1, 0)).eq(0)
    old = _selected(logits, ids, mask)
    ref = _selected(reference(states), ids, mask)
    k1, _ = kl.sampled_kl(old, ref, mask)
    rewards = kl.shape_token_rewards(k1, verify(ids, mask), mask, beta)
    values = critic(states).squeeze(-1).masked_fill(~mask, 0)
    terminal = ~F.pad(mask[:, 1:], (0, 1), value=False)
    raw, targets = gae(rewards, F.pad(values, (0, 1)), terminal, gamma, lam)
    std, mean = torch.std_mean(raw[mask], correction=0)
    advantages = ((raw - mean) / (std + 1e-8)).masked_fill(~mask, 0)
    return dict(ids=ids, mask=mask, old_log_probs=old, rewards=rewards,
                advantages=advantages, targets=targets), values


def ppo_step(actor, critic, reference, optimizer, states, verify, generator, *,
             epochs=2, beta=.1, gamma=1., lam=.95, clip_eps=.2, value_coef=.5, entropy_coef=.01):
    if epochs < 1:
        raise ValueError("Expected at least one epoch")
    batch, old_values = _rollout(actor, critic, reference, states, verify, generator, beta, gamma, lam)
    mask = batch["mask"]
    losses = []
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        logits = actor(states)
        new = _selected(logits, batch["ids"], mask)
        policy = ppo.ppo_policy_loss(new[mask], batch["old_log_probs"][mask],
                                     batch["advantages"][mask], clip_eps)
        value = ppo.ppo_value_loss(critic(states).squeeze(-1), old_values, batch["targets"], mask, clip_eps)
        loss = policy + value_coef * value - entropy_coef * ppo.masked_entropy(logits, mask)
        losses.append(loss.detach())
        loss.backward()
        optimizer.step()
    batch["losses"] = torch.stack(losses)
    return batch
