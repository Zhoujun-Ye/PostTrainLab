[简体中文](../../zh/part4-rsi/ch29_rsi_grounding_limits.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 29 · Model Collapse, Goodhart’s Law, and Independent Evaluation

## 1. Overview & Core Question

A training verifier accepts twice as many answers as last week. Did the solver learn the task, learn the verifier, or stop trying unusual solutions? **Grounding means checking the outcome against evidence the training loop cannot redefine.** We need two audits: what disappeared from the distribution, and what entered the accepted set by mistake.

## 2. Intuition & Visual Walkthrough

Suppose a checker catches 99% of wrong answers and recognizes 90% of right ones. On a hard frontier with only 1% truly correct proposals, would you train on everything it accepts?

```mermaid
flowchart TD
    A["10000 proposed answers"] --> B["100 truly correct"]
    A --> C["9900 wrong"]
    B --> D["90 true positives"]
    B --> E["10 missed solutions"]
    C --> F["99 false positives"]
    C --> G["9801 rejected errors"]
    D --> H["189 accepted: only 90 correct"]
    F --> H
```

Only $90/189\approx47.6$% of accepted samples are correct. Drawing ten times as many from the same distribution multiplies both counts; it does not fix precision. The ten missed solutions matter too: if they use a rare valid strategy, the next model may never see it.

## 3. Core Mathematics & Algorithm

### 1. Model Collapse: a shrinking cloud with a wandering center

Start at $\mathcal{N}(\mu_0,\sigma_0^2)$. Each generation draws $n\ge2$ independent observations from the previous fit, discards the old data and fits a Gaussian by maximum likelihood. Denote its mean and variance by $m_k,v_k$ with $m_0=\mu_0,v_0=\sigma_0^2$. The denominator is $n$, not $n-1$.

$$
m_k=\frac{1}{n}\sum_i Y_i,\qquad
v_k=\frac{1}{n}\sum_i(Y_i-m_k)^2
=\frac{1}{n}\sum_i(Y_i-m_{k-1})^2-(m_k-m_{k-1})^2.
$$

The last identity follows by expanding around the old center: the average deviation is exactly the shift in the mean. Conditional on history $\mathcal{F}_ {k-1}$, the first term has expectation $v_{k-1}$; the squared shift has expectation $v_{k-1}/n$ by independence. With $r=(n-1)/n$, iterate conditional expectations:

$$
\mathbb{E}[v_k\mid\mathcal{F}_ {k-1}]=r v_{k-1},\qquad
\mathbb{E} v_k=r^k\sigma_0^2.
$$

Now put $\xi_j=m_j-m_{j-1}$. Its conditional mean is zero, so $\mathbb{E} m_k=\mu_0$. That does **not** pull an individual run back to the origin. For $i<j$, the earlier shift is already known, hence $\mathbb{E}[\xi_i\xi_j]=\mathbb{E}[\xi_i\thinspace\mathbb{E}(\xi_j\mid\mathcal{F}_{j-1})]=0$. Variances add:

$$
\mathrm{Var}(m_k-\mu_0)=\sum_{j=1}^k\frac{\mathbb{E} v_{j-1}}{n}
=\frac{\sigma_0^2}{n}\sum_{j=0}^{k-1}r^j
=\sigma_0^2(1-r^k).
$$

For $n=10,k=10$, about 35% of initial variance remains inside the average fit; the other 65% shows up as variation **between fitted centers**. Averaging many runs can hide how narrow each one has become.

### 2. Discrete tails and Distribution Shift

A strategy with mass $a$ is missing from an independent sample with probability $(1-a)^n\approx e^{-na}$ for small $a$. At $a=0.001,n=100$ this is about 90.5%. In an unsmoothed frequency refit, missing means zero probability, and zero is absorbing without outside data.

Support cannot grow in that model. Entropy need not fall on **every** draw: a 90:10 distribution can yield a 50:50 sample. It falls in conditional expectation by concavity, since $\mathbb{E}[p_{k+1}\mid p_k]=p_k$. Shared neural parameters need not obey exact absorbing zeros. Audit behavior rather than assuming Gaussian decay for an LLM.

Consider two equally frequent tasks whose pass probabilities move from $(0.8,0.1)$ to $(1,0)$. Mean Pass@1 rises from 45% to 50%. But averaging $1-(1-p_x)^{10}$ over tasks gives about 82.6% before and 50% after. A whole task became unreachable.

### 3. Proxy Reward and the verifier bottleneck

Write the proxy as $\hat{R}=R^{\star}+\delta$. Maximizing $\mathbb{E}_ {\pi}\hat{R}-\beta D_{\mathrm{KL}}(\pi \parallel \pi_{\mathrm{ref}})$ gives the exponential tilt below. Here $\beta>0$ is a penalty coefficient, the **reciprocal** of Chapter 28's inverse temperature.

$$
\pi_\beta(y\mid x)\propto\pi_{\mathrm{ref}}(y\mid x)e^{\hat{R}(x,y)/\beta},\qquad
\mathbb{E}_ {\pi_\beta}R^{\star}=\mathbb{E}_ {\pi_\beta}\hat{R}-\mathbb{E}_ {\pi_\beta}\delta.
$$

An error averaging zero on the reference can be positive after selection. As $\beta$ decreases, high proxy scores dominate. A proxy gain of 0.08 with an increase of 0.12 in mean error is a **true loss of 0.04**. A related self-judge can share the generator's blind spots.

For binary checks let $p^{\star}=\mathbb{P}(R^{\star}=1)$, $f=\mathbb{P}(\hat{R}=1\mid R^{\star}=0)$ and $h=\mathbb{P}(\hat{R}=0\mid R^{\star}=1)$. Partition by truth, then condition on acceptance:

$$
\mathbb{P}(\hat{R}=1)=p^{\star}(1-h)+(1-p^{\star})f,\qquad
\mathbb{P}(R^{\star}=1\mid\hat{R}=1)=\frac{p^{\star}(1-h)}{p^{\star}(1-h)+(1-p^{\star})f}.
$$

For a majority of genuine positives, require $f<p^{\star}(1-h)/(1-p^{\star})$ when $0<p^{\star}<1$. In the opening example the threshold is about 0.91%. A deterministic checker can stay unchanged while $f$ rises because the policy finds new kinds of wrong answers. Re-estimate rates on current outputs.

## 4. Pitfalls & Practical Insights

| Domain | Primary check | What can still pass | Independent audit |
|---|---|---|---|
| Formal math | Proof kernel | Correct proof of the wrong statement | Compare formal and intended claims |
| Code and kernels | Tests and profiler | Untested shapes or silent numerical errors | Hidden edge cases and precision checks |
| ML research | Validation runs | Benchmark tuning or a lucky seed | Predeclare tasks and repeat seeds |
| Open-ended work | Human or rubric | Style bias or missing criteria | Blind independent review of outcomes |

> [!WARNING]
> A validation split used repeatedly for promotion is part of selection. Reserve an untouched final audit suite. Never use a rising self-score as its replacement.

> [!TIP]
> When the grader changes, save both policies' outputs and score each with **both** graders. Compare policies within a grader and graders on identical outputs. Log proposer, archive, checker, harness and budget versions.

> [!NOTE]
> Inspect newly verified solutions, lost task IDs and Pass@k at several budgets. Token entropy can rise through varied wording while every answer uses the same strategy.

## 5. Hands-On Exercises & Self-Check

Revisit exercise 38 · [38_search_distill.py](../../../exercises/38_search_distill.py) · [Tests](../../../tests/test_38_search_distill.py) · [Worked answer](../../../reference/38_search_distill.py)

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 38
POSTTRAINLAB_TARGET=reference bash run-test 38
```

Trace `search_distill_round` with a thought experiment: two rows share logits, one train and one held out. Only answer A passes the training `verifier`, but only B is true on the held-out row. If A is sampled, `verified_loss` pushes up A. With two directly shared logits and a positive plain SGD step, B loses probability. `coverage` can be 1 while `after < before`. This shows disagreement, not whether its cause is a bad verifier or a task shift.

1. If the false-positive rate halves in the opening example, what fraction of accepted answers is now correct in expectation?
2. Which two comparisons in the two-policy, two-grader audit distinguish a stricter checker from a worse policy?

## 6. Further Reading & Navigation

[Model Collapse](https://arxiv.org/abs/2305.17493) · [Scaling Laws for Reward Model Overoptimization](https://arxiv.org/abs/2210.10760) · [HumanEval and Pass@k](https://arxiv.org/abs/2107.03374)

[ALGORITHMS.md](../../../ALGORITHMS.md)

[Previous: 28](ch28_rsi_search_distill_evolution.md) · [Next: Appendix A](../appendix/appendix_a_theoretical_synthesis.md)
