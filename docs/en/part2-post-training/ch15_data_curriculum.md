[简体中文](../../zh/part2-post-training/ch15_data_curriculum.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 15 · Data Curation, Difficulty Frontiers and Curriculum

## 1. Overview & Core Question

The same prompt might yield eight failures yesterday, an occasional success today and eight successes next week. For group-relative RLVR, the middle stage offers contrast. Curriculum learning tracks this moving frontier. But **is the prompt most likely to produce disagreement worth the most budget?**

## 2. Intuition & Visual Walkthrough

Draw equally from two families with current pass rates 0.5 and 0.1. Sample four independent attempts per group and keep only groups with both outcomes.

```text
family   pass rate   all pass   all fail   mixed    share after filtering
A           .5        .0625      .0625     .8750          71.8%
B           .1        .0001      .6561     .3438          28.2%
```

With 400 attempts you can draw 100 groups and expect 60.94 accepted groups. Switch to eight attempts and even perfect acceptance yields only 50 groups. Maximizing acceptance per group and maximizing accepted groups per budget differ.

## 3. Core Mathematics & Algorithm

### From Variance to Mixed Groups

Fix the policy, decoding settings, length limit and verifier. Let $p=p(x)=\mathbb{P}_ {y\sim\pi_{\mathrm{old}}}(R(x,y)=1)$. Binary rewards satisfy $R^2=R$, so

$$
\mathrm{Var}(R\mid x)=p-p^2=\frac{1}{4}-(p-\frac{1}{2})^2.
$$

Conditional on a prompt, all-pass and all-fail are disjoint for G independent attempts. Their complement is the mixed event M. For proposal $\mu$, total probability and Bayes' rule give

$$
q_G(x)=1-p^G-(1-p)^G,\qquad Z=\mathbb{E}_{x\sim\mu}[q_G(x)],
$$

$$
\mathbb{E}[N_{\mathrm{mixed}}]=\lfloor B/G\rfloor Z,\qquad
\mathbb{P}(x\mid M)=\frac{\mu(x)q_G(x)}{Z}\quad(Z>0).
$$

Here B counts attempts. G equal to one gives no contrast. If shared randomness correlates attempts, the powers need not describe the joint events.

### Does Dynamic Sampling Rotate the Gradient?

Let $U$ be the group update before reduction. With only group-centered outcomes, $U=0$ outside M. Write $v_x=\mathbb{E}[U\mid x,M]$. Compare three implementations:

```text
unfiltered: draw x, draw group, count zero updates too
global:     repeat (draw x, draw group) until mixed
per-prompt: draw x once, repeat (draw group for x) until mixed
```

$$
g_{\mathrm{raw}}=\sum_x\mu(x)q_G(x)v_x,\qquad
g_{\mathrm{global}}=\frac{g_{\mathrm{raw}}}{Z},\qquad
g_{\mathrm{retry}}=\sum_x\mu(x)v_x.
$$

Since $\mathbb{E}[U]=\mathbb{P}(M)\mathbb{E}[U\mid M]$, at fixed policy, independent fresh proposals and equal group weights, global rejection changes the prompt histogram but only rescales the expected update. Retrying each prompt divides its contribution by its own acceptance rate. For conditional vectors $(1,0),(0,1)$, global rejection gives about $(0.718,0.282)$ versus $(0.5,0.5)$ for retries.

### The Quantity We Want Is Transfer

For a small plain step along prompt x's expected ascent direction $g_x$, first-order target gain per unit step size and expected cost $c_x>0$ is

$$
\frac{\nabla_\theta J_{\mathrm{target}}^\top g_x}{c_x}
=\frac{\Vert\nabla_\theta J_{\mathrm{target}}\Vert\thinspace\Vert g_x\Vert\cos\alpha}{c_x}.
$$

The target gradient is usually unknown. Pass rate tells us neither the angle $\alpha$ nor the cost of long generations or tool calls. Noisy grading can produce high variance with little transfer.

## 4. Pitfalls & Practical Insights

> [!WARNING]
> The global scaling proof need not hold with KL gradients on discarded groups, random valid-token denominators or changed proposals. Per-prompt retries cost $1/q_G(x)$ groups on average and never finish at zero acceptance.

> [!TIP]
> Deduplicate templates and hold out whole families to test transfer rather than familiarity. Start with short budgets to cut latency, monitor truncation and expand as needed. For broken tool syntax or near-zero success, bridge with demonstrations or [OPD](ch13_opd.md) before returning to outcome rewards.

## 5. Hands-On Exercises & Self-Check

- Revisit [19_group_sampling.py](../../../exercises/19_group_sampling.py) · [Tests](../../../tests/test_19_group_sampling.py) · [Reference](../../../reference/19_group_sampling.py)

- `sampling_stats` takes `[N]` pass rates and normalized proposal weights. Return detached mixed probabilities, a scalar expected count and the filtered distribution. Use zero weights if acceptance is impossible. Raise `ValueError` for G below 1 or negative budget.
- `filter_gradients` receives `updates[N,D]` already conditional on acceptance. Return detached `[D]` vectors in unfiltered, global and per-prompt order. Raise `ValueError` if any positive-mass prompt cannot be accepted.

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 19
```

**Self-check**

1. How can the accepted mix change without rotating the expected gradient?
2. How would you distinguish an unsolved task from one whose solutions are truncated?

## 6. Further Reading & Navigation

[DeepSeek-V4.1-Flash Sec. 5.1](https://arxiv.org/html/2609.19969v1#S5.SS1) · [Algorithm Index](../../../ALGORITHMS.md)

[Previous: 14](ch14_mopd.md) · [Next: 16](ch16_rewards_verifiers.md)
