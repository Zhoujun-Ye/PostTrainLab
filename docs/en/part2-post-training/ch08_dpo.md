[简体中文](../../zh/part2-post-training/ch08_dpo.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 08 · DPO: Learning from Pairs

## 1. Overview & Core Question

A reviewer chooses A over B for one prompt. A conventional RLHF pipeline could fit a scorer and then generate new answers to optimize its score. Direct Preference Optimization (DPO) asks instead: **how much has the policy improved the winner’s odds relative to the reference?** Updates need neither a separate reward model nor online rollouts.

## 2. Intuition & Visual Walkthrough

Suppose the reference assigns the winner and loser probabilities 0.20 and 0.10. After an update both fall, to 0.15 and 0.025. Other answers absorb the remaining mass. Set $\beta=1$:

```text
                 winner / loser     relative odds     predicted preference
reference        .20 / .10 = 2       2 / 2 = 1         1 / (1+1) = .50
policy           .15 / .025 = 6      6 / 2 = 3         3 / (1+3) = .75
```

Loss falls from $-\log 0.5$ to $-\log 0.75$. The winner is harder to sample, yet the preference prediction improves. The 0.75 belongs to the comparison model, not the probability of generating the winner.

## 3. Core Mathematics & Algorithm

Step 1: Express reward through the policy

Fix $x$ and abbreviate $q=\pi_{\mathrm{ref}}(\cdot\mid x)$. Restrict policies to its support, take $\beta>0$, and assume finite rewards and a finite partition function. Define

$$
Z(x)=\sum_y q(y)e^{r(x,y)/\beta},\qquad
\pi^{\star}(y\mid x)=\frac{q(y)e^{r(x,y)/\beta}}{Z(x)}.
$$

This normalizes by construction. Why is it the unique optimum? Move reward inside the logarithm, then substitute $Z(x)\pi^{\star}$ in the denominator:

$$
\mathbb{E}_ {\pi}[r]-\beta D_{\mathrm{KL}}(\pi \parallel q)
=-\beta\mathbb{E}_ {\pi}\log\frac{\pi(y)}{q(y)e^{r(x,y)/\beta}}
=\beta\log Z(x)-\beta D_{\mathrm{KL}}(\pi \parallel \pi^{\star}).
$$

Apply $-\log u\ge 1-u$ with $u=\pi^{\star}/\pi$ wherever $\pi>0$. The divergence is at least $1-\sum_{y:\pi(y)>0}\pi^{\star}(y)\ge0$, with equality only for identical distributions. This gives a unique Gibbs policy per prompt. Inverting it leaves a prompt-specific offset:

$$
r(x,y)=\beta\log\frac{\pi^{\star}(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}+\beta\log Z(x).
$$

Step 2: Why not enumerate completions?

Bradley-Terry assumes $P(y_w\succ y_l\mid x)=\sigma(r_w-r_l)$ with $\sigma(z)=1/(1+e^{-z})$. Both answers share $x$, so the offsets cancel. Parameterize the candidate optimal policy by $\pi_\theta$ and write

$$
u_\theta(y)=\sum_{t=1}^{|y|}\log\frac{\pi_\theta(y_t\mid x,y_{<t})}{\pi_{\mathrm{ref}}(y_t\mid x,y_{<t})},
\qquad \Delta_\theta=\beta(u_\theta(y_w)-u_\theta(y_l)).
$$

$$
\mathcal{L}_ {\mathrm{DPO}}=-\mathbb{E}_ {(x,y_w,y_l)\sim\mathcal{D}_ {\mathrm{pref}}}
[\log\sigma(\Delta_\theta)].
$$

Sum rather than average because autoregressive sequence probabilities multiply. Averaging puts answers of different lengths on different scales.

Step 3: Which pairs matter most?

Since $\sigma'=\sigma(1-\sigma)$, we have $(-\log\sigma(z))'=-\sigma(-z)$. The dataset and reference are fixed. With $g_y=\nabla_\theta\log\pi_\theta(y\mid x)$,

$$
\nabla_\theta\mathcal{L}_ {\mathrm{DPO}}
=-\beta\mathbb{E}[\sigma(-\Delta_\theta)(g_{y_w}-g_{y_l})].
$$

Pairs ranked worse than the reference receive weight above one half; large positive margins get almost none. The example’s weight falls from 0.5 to 0.25. Winner-only SFT has neither the rejected gradient nor this measure of pair difficulty.

```text
ids, mask = flatten_pairs(batch)                 # [2B,L]
score(model) = sum_masked(log_softmax(model(ids)[:, :-1].float())
                          .gather_targets(ids[:, 1:]), mask[:, 1:])
relative = reshape(score(actor) - stop_gradient(score(reference)), [B,2])
margin = beta * (relative[:, 0] - relative[:, 1])
loss = mean(softplus(-margin))
zero_grad(); backward(loss); step()
```

What a comparison graph cannot tell us

Suppose the only comparisons are A versus B and C versus D. Double the first component’s probabilities and renormalize everything. Neither edge’s log difference changes. In general add a separate constant to $u_\theta$ per connected component. Normalization removes only one degree of freedom, leaving $K-1$ relative masses unidentified for an unrestricted policy with $K$ components. A hundred more A versus B labels cannot replace one B versus C comparison.

## 4. Pitfalls & Practical Insights

> [!WARNING]
> Track both absolute log-probs. Shared parameters do not guarantee opposite movements, and generalization across components is not evidence from labels.

> [!NOTE]
> Static pairs miss new failure modes. Iterative DPO can refresh pairs but is not an on-policy gradient with a value baseline. Neither length normalization nor dropping the reference repairs labels confounded by verbosity.

## 5. Hands-On Exercises & Self-Check

Exercise 13 takes four `[B]` sequence scores. Use stable `logsigmoid` and differentiate only the two policy inputs. In 14 start from `[B,2,L]`, winner first. Mask shifted targets, never generate, clear stale gradients, update once and return the detached pre-step scalar.

- [13_dpo.py](../../../exercises/13_dpo.py) · [Tests](../../../tests/test_13_dpo.py) · [Reference](../../../reference/13_dpo.py)
  `dpo_loss`
- [14_dpo_step.py](../../../exercises/14_dpo_step.py) · [Tests](../../../tests/test_14_dpo_step.py) · [Reference](../../../reference/14_dpo_step.py)
  `dpo_step`

From the repository root, test your implementation:

```bash
export POSTTRAINLAB_TARGET=exercises
bash run-test 13
bash run-test 14
```

1. When policy and reference coincide, why is loss $\log 2$ but the gradient not necessarily zero?
2. Which step breaks if the two answers come from different prompts?

## 6. Further Reading & Navigation

[DPO](https://arxiv.org/abs/2305.18290) · [InstructGPT](https://arxiv.org/abs/2203.02155) · [Algorithm Index](../../../ALGORITHMS.md)

[Previous · ch07](ch07_ppo.md) · [Next · ch09](ch09_grpo.md)
