[简体中文](../../zh/part2-post-training/ch11_gspo.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 11 · GSPO and TIS: Two Ratios, Two Problems

## 1. Overview & Core Question

An answer earns one score. Why are some tokens clipped while others still learn? And why might replay probabilities disagree with generation before a single optimizer step? **One question concerns the unit of a clipping decision; the other concerns the distribution that actually produced the sample.**

Group Sequence Policy Optimization (GSPO) clips whole answers. Truncated Importance Sampling (TIS) caps weights used to correct engine mismatch. Start by separating the two comparisons.

## 2. Intuition & Visual Walkthrough

Suppose two valid tokens have new-to-old ratios 1.44 and $1/1.44$, with positive advantage. Use a symmetric tolerance of 0.2 for illustration:

```text
                         token 1        token 2
ratio                     1.44           0.6944...
GRPO gate                 flat           active
GSPO mean log-ratio       (log(1.44) + log(1/1.44)) / 2 = 0
GSPO ratio                exp(0) = 1
GSPO gate                 active         active
```

The second token is below the band, but positive advantage calls for recovery. In GSPO the shifts cancel and the whole answer remains active. The arithmetic mean, about 1.067, is not the statistic used here.

## 3. Core Mathematics & Algorithm

Sequence-Level Importance Ratio: Average logs before exponentiating

Let $h_{i,t}=(x,y_{i,<t})$, $b=\pi_{\theta_{\mathrm{old}}}$ and $L_i$ be the valid response length. Autoregressive factorization gives the exact sequence ratio:

$$
r_{i,t}=\frac{\pi_\theta(y_{i,t}\mid h_{i,t})}{b(y_{i,t}\mid h_{i,t})},\qquad
\frac{\pi_\theta(y_i\mid x)}{b(y_i\mid x)}
=\prod_{t=1}^{L_i}r_{i,t}.
$$

If every step has ratio 1.01, the product exceeds twenty thousand after 1,000 steps. Log space avoids intermediate product overflow but does not change that weight. GSPO takes the $L_i$-th root:

$$
u_i=\frac{1}{L_i}\sum_{t=1}^{L_i}
[\log\pi_\theta(y_{i,t}\mid h_{i,t})-\log b(y_{i,t}\mid h_{i,t})],
\qquad s_i=e^{u_i}=\left(\prod_t r_{i,t}\right)^{1/L_i}.
$$

Now the answer is 1.01. This geometric mean is a surrogate, no longer an exact change of sequence measure. Keep the group-standardized advantage $\hat{A}_i=(R_i-\bar{R})/(\hat{\sigma}+\delta)$ and compare once per answer:

$$
J_{\mathrm{GSPO}}=\mathbb{E}\left[\frac{1}{G}\sum_i
\min(s_i\hat{A}_i,\mathrm{clip}(s_i,1-\epsilon_l,1+\epsilon_h)\hat{A}_i)\right].
$$

A shared gate, not a shared direction

Write $g_{i,t}=\nabla_\theta\log\pi_\theta(y_{i,t}\mid h_{i,t})$. The old policy is frozen, so $\nabla_\theta u_i=\sum_t g_{i,t}/L_i$. The exponential chain rule gives $\nabla_\theta s_i=s_i\nabla_\theta u_i$. With $I$ indicating the active branch, away from kinks and without KL, the contributions before group averaging are

$$
\nabla_\theta J_i^{\mathrm{GRPO}}=\frac{\hat{A}_ {i}}{L_i}\sum_t I_{i,t}r_{i,t}g_{i,t},
\qquad
\nabla_\theta J_i^{\mathrm{GSPO}}=I_i\frac{s_i\hat{A}_ {i}}{L_i}\sum_t g_{i,t}.
$$

The gate $I_i$ is zero for positive advantage above $1+\epsilon_h$ or negative advantage below $1-\epsilon_l$. At collection all ratios equal one and the expressions coincide. Reuse reveals the difference: GSPO shares one coefficient across valid positions, but their score vectors still differ.

```text
ids, mask, old = sample_groups_without_grad(actor, prompts, G)
A = freeze(standardize_per_prompt(verify(ids, mask)))
repeat epochs:
    new = replay_log_probs(actor, prompts, ids)
    u = sum_valid(new - old, mask) / count_valid_per_response(mask)
    s = exp(u)
    gain = minimum(s*A, clamp(s, 1-low, 1+high)*A)
    minimize(-mean_over_responses(gain))
```

TIS: Who generated the data before optimization?

At one checkpoint, quantization, parallelism, batching and numerical kernels can make inference distribution $a=\pi_{\mathrm{infer}}$ differ from the old training-side distribution $b=\pi_{\mathrm{train}}$. Factor a token ratio:

$$
\frac{\pi_\theta}{a}=\underbrace{\frac{\pi_\theta}{b}}_ {\mathrm{update}}
\underbrace{\frac{b}{a}}_{\mathrm{engine}}.
$$

The total ratio on the left can differ from one before training starts. At fixed prefix, if $a$ covers the support of $b$, then $\rho(v)=b(v)/a(v)$ yields $\mathbb{E}_a[\rho f]=\sum_v b(v)f(v)=\mathbb{E}_b[f]$. This corrects conditional actions, not missing prefixes.

A tail token with $a(v)=0.001,b(v)=0.02$ gets weight 20. Cap it at $C=5$. For the indicator of that token, expected contribution falls from 0.02 to 0.005. The missing 0.015 is the magnitude of the truncation bias. In general, with $(z)_ +=\max(z,0)$, use $\min(\rho,C)=\rho-(\rho-C)_+$:

$$
\mathbb{E}_ {a}[\min(\rho,C)f]=\mathbb{E}_ {b}[f]-\mathbb{E}_ {a}[(\rho-C)_+f].
$$

A smaller cap limits tail influence but discards more weight. For signed $f$ the bias need not have a fixed sign. Taking $C$ to infinity restores exact correction and potentially high variance.

## 4. Pitfalls & Practical Insights

> [!WARNING]
> MoE routing changes can spike local ratios. Changing one log-ratio by $d$ moves $\log s_i$ by only $d/L_i$, but opposite shifts can also hide each other. Monitor token tails and sequence clipping separately rather than copying PPO tolerances.

> [!NOTE]
> Engine mismatch can occur at identical weights. Policy lag arises from stale asynchronous checkpoints even with identical engines. Bounding staleness trades throughput for bias; it is distinct from TIS.

## 5. Hands-On Exercises & Self-Check

In 23 return broadcast advantages in `[B,G,T]` but average loss over answers. Include the first EOS, match replay temperature and use default tolerances `(3e-4, 4e-4)`. Revisit `gspo_loss` in 20 with `[N,T]` inputs. Exercise 29 separately computes detached `old/rollout` probability ratios with only an upper cap and zero masked entries. Do not add it to the interface of 23.

- [23_gspo_step.py](../../../exercises/23_gspo_step.py) · [Tests](../../../tests/test_23_gspo_step.py) · [Reference](../../../reference/23_gspo_step.py)
  `gspo_step`
- Revisit: [20_rlvr_variants.py](../../../exercises/20_rlvr_variants.py) · [Tests](../../../tests/test_20_rlvr_variants.py) · [Reference](../../../reference/20_rlvr_variants.py)
  `informative_groups`, `dapo_loss`, `dr_grpo_loss`, `gspo_loss`, `cispo_loss`, `overlong_penalty`
- Revisit: [29_rollout_correction.py](../../../exercises/29_rollout_correction.py) · [Tests](../../../tests/test_29_rollout_correction.py) · [Reference](../../../reference/29_rollout_correction.py)
  `token_tis_weights`

From the repository root, test your implementation:

```bash
export POSTTRAINLAB_TARGET=exercises
bash run-test 23
bash run-test 20
bash run-test 29
```

1. For reciprocal token ratios, does a sequence ratio of one imply zero gradient?
2. Can raising the TIS cap recover a token that inference never samples but training assigns positive probability?

## 6. Further Reading & Navigation

[GSPO](https://arxiv.org/abs/2507.18071) · [TIS](https://www.opt-ml.org/papers/2025/paper116.pdf) · [AReaL](https://proceedings.neurips.cc/paper_files/paper/2025/hash/33c00862bfa29ac72ecf630a41e19352-Abstract-Conference.html) · [Algorithm Index](../../../ALGORITHMS.md)

[Previous · ch10](ch10_dapo_drgrpo.md) · [Next · ch12](ch12_cispo.md)
