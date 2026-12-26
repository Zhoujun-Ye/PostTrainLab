[简体中文](../../zh/part3-agentic-rl/ch25_agentic_replay_hybrid.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 25 · Replaying Rare Successes: Online Credit and Imitation

## Overview & Core Question

A group of eight attempts fails every test. With binary outcomes, each centered reward is $0-0=0$. At a 5% independent success rate this happens with probability $0.95^8\approx0.663$. The agent needs to see a successful recovery, yet the online baseline needs to describe what the agent **actually sampled**. Can Experience Replay do both?

Rare Success Replay stores verified trajectories from earlier checkpoints or stronger policies. A stored win is evidence that a solution exists. It is not evidence that the current agent wins once every eight tries.

## Intuition & Visual Walkthrough

Suppose an old run called a tool with a bad path, read the error, corrected the path and fixed the bug. Keep the recovery intact for imitation. Meanwhile, estimate relative credit from the fresh group alone.

```mermaid
flowchart TD
  A["Fresh attempts: 0, 0, 0, 0"] --> B["Online mean: 0"]
  B --> C["Clipped RL loss"]
  D["Stored recovery: verified"] --> E["Mask observations"]
  E --> F["Weighted action NLL"]
  C --> G["Add losses and update policy"]
  F --> G
```

If instead we replace the fourth failure by a guaranteed win, the mean becomes 0.25. Each remaining failure gets $-0.25$ before standardization. No new comparison among the three failures explains which one came closest. The change came entirely from sample selection.

## Core Mathematics & Algorithm

### Policy shift: who generated the actions?

Start with an **unfiltered** trajectory $\tau$ from behavior policy $\pi_\beta$ on task $x$. Assume coverage of the target distribution and identical initial conditions and environment kernels. Each turn contributes one action probability and one observation probability:

$$
P_\pi(\tau\mid x)=\prod_{k=1}^T\pi(a_k\mid h_k)P_{\mathcal{E}}(o_k\mid h_k,a_k).
$$

Take the ratio on the same recorded history. Observation factors cancel; expand each action autoregressively into tokens $z_t$, with $m_t=1$ only for policy actions:

$$
w(\tau)=\frac{P_\theta(\tau\mid x)}{P_{\pi_\beta}(\tau\mid x)}
=\prod_k\frac{\pi_\theta(a_k\mid h_k)}{\pi_\beta(a_k\mid h_k)}
=\prod_{t:m_t=1}\frac{\pi_\theta(z_t\mid z_{<t})}{\pi_\beta(z_t\mid z_{<t})}.
$$

Tool outputs remain in $z_{<t}$ even though their probabilities are absent from the product. For a trajectory statistic $f$, multiplying by $w$ converts $\mathbb{E}_ {P_{\pi_\beta}}[wf]$ to $\mathbb{E}_ {P_\theta}[f]$. But even a ratio of 1.01 repeated 1,000 times gives about 20,959. Adding log ratios helps numerical stability, not statistical variance.

### Selection bias: which trajectories survived?

Let $p_\beta(x)>0$ be the behavior policy's pass probability. A buffer keeping only wins samples from

$$
q_+(\tau\mid x)=\frac{P_{\pi_\beta}(\tau\mid x)\mathbf{1}\lbrace R(\tau)=1\rbrace}{p_\beta(x)}.
$$

Multiplying this by $w$ leaves the indicator and normalization in place. Even when the policies coincide and $w=1$, no failure can appear. A success-only buffer cannot reconstruct the full rollout distribution by ordinary policy ratios.

For a fixed group size $G$, take one guaranteed success and $G-1$ fresh independent draws with pass probability $p=p_{\theta_{\mathrm{old}}}(x)$. Linearity gives

$$
\bar{R}_ {\mathrm{mix}}=\frac{1+\sum_{i=1}^{G-1}R_i}{G},
\qquad \mathbb{E}[\bar{R}_{\mathrm{mix}}]=\frac{1+(G-1)p}{G}
=p+\frac{1-p}{G}.
$$

$$
\mathbb{E}[R_i-\bar{R}_{\mathrm{mix}}]=-\frac{1-p}{G}
\quad (i\text{ online}).
$$

With $G=8,p=0.05$, the expected baseline jumps to 0.16875. The shift is largest on hard tasks, precisely where replay is tempting. This calculation concerns **centered rewards**; dividing by a random standard deviation or clipping gradients requires separate analysis.

### Off-Policy Hybrid: combine losses, not groups

Minimize $\mathcal{L}_ {\mathrm{RL}}=-J_{\mathrm{RL}}$ on fresh data. For each verified replay with $N^+=\sum_t m_t>0$, average negative log-likelihood (NLL) over its actions first, then average over trajectories in the fixed buffer $\mathcal{B}_+$:

$$
\mathcal{L}_ {\mathrm{hybrid}}=\mathcal{L}_ {\mathrm{RL}}
-\lambda_{\mathrm{NLL}}\mathbb{E}_ {\tau^+\sim\mathcal{B}_ +}
\left[\frac{1}{N^+}\sum_t m_t\log\pi_\theta(z_t\mid z_{<t})\right].
$$

The buffer is fixed during differentiation. There is no derivative of its sampling probabilities, but the current policy's log probabilities **must** retain gradients:

$$
\nabla_\theta\mathcal{L}_ {\mathrm{hybrid}}=\nabla_\theta\mathcal{L}_ {\mathrm{RL}}
-\lambda_{\mathrm{NLL}}\mathbb{E}_ {\tau^+\sim\mathcal{B}_ +}
\left[\frac{1}{N^+}\sum_t m_t\nabla_\theta\log\pi_\theta(z_t\mid z_{<t})\right].
$$

For $\lambda_{\mathrm{NLL}}>0$, descent raises likelihood on demonstrated actions, in the forward-KL direction from demonstrations to policy. That may make fresh wins frequent enough for online comparisons to resume. This is an intentional auxiliary objective, not an unbiased reconstruction of online RL.

### Alternative: a genuine token mixture

If the behavior distribution at **each token** is actually $\mu_\alpha=(1-\alpha)\pi_{\theta_{\mathrm{old}}}+\alpha\pi_\beta$ for $0<\alpha<1$, use its density in the denominator. At a common prefix, nonnegativity of the second component implies

$$
r_t^{\mathrm{mix}}(\theta)=\frac{\pi_\theta(z_t\mid z_{<t})}{\mu_\alpha(z_t\mid z_{<t})},
\qquad r_t^{\mathrm{mix}}(\theta_{\mathrm{old}})\le\frac{1}{1-\alpha}.
$$

At $\alpha=0.2$ this caps a single old-policy ratio at 1.25. It does not bound the entire product by 1.25, hold after arbitrary policy drift, or undo outcome filtering. Choosing one policy once per episode also gives a mixture of products, not this product of mixtures.

## Pitfalls & Practical Insights

> [!WARNING]
> Check tool versions and rerun the current verifier before trusting old wins. Changed observation kernels invalidate cancellation; changed grading alone can invalidate the success label even when the transcript remains possible.

> [!TIP]
> Log fresh pass rate and replay NLL separately. Falling imitation loss with flat online success is a reason to inspect transfer, not to count stored wins in the online metric.

## Hands-On Exercises & Self-Check

**Revisit Exercise 33.** [33_agentic_replay.py](../../../exercises/33_agentic_replay.py) · [Tests](../../../tests/test_33_agentic_replay.py) · [Worked solution](../../../reference/33_agentic_replay.py)

- 33a `rft_loss(log_probs, action_mask, verified)`: use `[B,T]` log probabilities and Boolean action masks with `[B]` terminal labels. Keep even the actions before tool errors in successful recoveries. Skip rejected and empty rows; if none remain, return a differentiable zero.
- 33b `hybrid_replay_loss(online_loss, replay_log_probs, replay_mask, verified, weight)`: add `weight` times 33a to the supplied online loss. Preserve both gradient paths. Do not recompute online advantages.

Check the reduction: for two verified rows with action NLLs `[2]` and `[0,0,0]`, the result is $(2+0)/2=1$, not $2/4$. With online loss 0.7 and weight 0.2 the hybrid loss is 0.9.

```bash
bash run-test 33
```

1. Why does a buffer collected by the current policy still shift the baseline if it stores only successes?
2. With no usable replay, what should happen to the online loss and its gradient?

## Further Reading & Navigation

Revisit [multi-turn objectives](ch22_agentic_mt_grpo.md) for the online side. Compare the sampling assumptions above with [GiGPO's within-task groups](ch23_agentic_tree_gigpo.md).

[Algorithm guide](../../../ALGORITHMS.md) · [Previous (24)](ch24_agentic_vapo_vineppo.md) · [Next (26)](ch26_agentic_context_scaling.md)
