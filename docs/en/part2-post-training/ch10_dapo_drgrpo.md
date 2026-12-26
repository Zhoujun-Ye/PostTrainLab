[简体中文](../../zh/part2-post-training/ch10_dapo_drgrpo.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 10 · DAPO and Dr. GRPO: What Weights Each Token?

## 1. Overview & Core Question

In long-horizon RLVR, wrong answers keep getting longer. Does the policy favor verbosity, or does the loss penalize each step of a long failure less? DAPO changes clipping, sampling, reduction and reward. Dr. GRPO asks a narrower question: **what if we remove both sample-dependent divisors?**

## 2. Intuition & Visual Walkthrough

Freeze one pair: a correct 2-token answer and a wrong 8-token answer, with rewards 1 and 0 and a length limit of 10. Disable length penalties and ignore stabilizers. Centering gives $\pm0.5$; standardization gives $\pm1$. At equal policies without KL:

| Method | Per correct token | Per wrong token | Coefficient sums per answer |
|---|---:|---:|---|
| GRPO | +0.25 | -0.0625 | +0.5, -0.5 |
| DAPO | +0.10 | -0.10 | +0.2, -0.8 |
| Dr. GRPO | +0.025 | -0.025 | +0.05, -0.2 |

GRPO assigns equal reduction weight to answers. The other methods share a denominator across valid tokens. The last column sums coefficients only: score vectors point in different directions, so these are not gradient norms.

## 3. Core Mathematics & Algorithm

Four DAPO changes

**1. Clip-Higher.** At a given prefix, increasing old probability $p_0$ by $\Delta p$ gives $r=\pi_\theta/\pi_{\theta_{\mathrm{old}}}=1+\Delta p/p_0$. Moving from 0.01 to 0.0125 or 0.50 to 0.5025 adds the same amount but gives ratios 1.25 and 1.005.

$$
F_{a,b}(r,A)=\min(rA,\mathrm{clip}(r,1-a,1+b)A).
$$

With $a=0.2,b=0.28$, the rare positive-advantage token at 1.25 still has a gradient where symmetric 0.2 would flatten it. The negative-advantage floor remains 0.8. This extends the incentive to reinforce exploratory actions, not a hard probability constraint.

**2. Dynamic Sampling.** Keep a group by correctness $c_i\in\lbrace0,1\rbrace$, with event $E=\lbrace0<\sum_i c_i<G\rbrace$. For independent draws at pass rate $p_x$, subtract all-pass and all-fail cases and apply Bayes’ rule:

$$
q_G(x)=1-p_x^G-(1-p_x)^G,\qquad
p_{\mathrm{eff}}(x)=\frac{p_{\mathcal{D}}(x)q_G(x)}{\mathbb{E}_ {x'\sim p_{\mathcal{D}}}[q_G(x')]}.
$$

With fresh independent prompts, expect $1/\mathbb{E}[q_G]$ proposals per acceptance. Two equally common prompt types with pass rates 0.5 and 0.9 have acceptance rates 0.5 and 0.18 for $G=2$. The first now accounts for $0.5/0.68\approx74$% of retained groups. This mix evolves with the policy.

**3. Token-level reduction.** For responses $I$ in retained groups, let $L_i$ count valid tokens and $A_i$ be standardized within each prompt. Without reference KL maximize

$$
J_{\mathrm{DAPO}}=\mathbb{E}\left[
\frac{\sum_{i\in I}\sum_{t=1}^{L_i} F_{a,b}(r_{i,t},A_i)}
{\sum_{i\in I}L_i}\right].
$$

Divide once over the retained batch. If microbatches have 10 and 90 valid tokens, combine their means in a 1:9 ratio, not equally.

**4. Overlong reward shaping.** Hard truncation can conflate unfinished reasoning with wrong reasoning. For limit $T$ and window $0<W\le T$, introduce a gradual length cost:

$$
P(L)=\mathrm{clip}\left(\frac{T-W-L}{W},-1,0\right),\qquad R_i=\mathrm{score}_i+P(L_i).
$$

With $T=100,W=20$, lengths 80, 90, 100 and 110 receive 0, -0.5, -1 and -1. Compute advantages from $R_i$ without differentiating discrete length. Wider windows start penalizing shorter answers too.

```text
for batch in initial_then_reserve:
    sample_once_and_freeze(batch)
    keep = nonconstant_per_group(acc)
    A = standardize_per_group(score + optional_length_penalty)
    fill_slots_in_order(keep, A)
    if full: break
if any_survivors:
    repeat epochs: minimize(-retained_token_mean(F_low_high(r, A)))
```

Dr. GRPO: What does a fixed denominator change?

Keep the group mean baseline, omit the standard deviation and restore symmetric clipping. For one group,

$$
D_i=R_i-\bar{R},\qquad
J_{\mathrm{Dr.GRPO}}=\mathbb{E}\left[
\frac{1}{GT}\sum_i\sum_{t=1}^{L_i} F_{\epsilon,\epsilon}(r_{i,t},D_i)\right].
$$

At the active starting point $\nabla_\theta r=\nabla_\theta\log\pi_\theta$. Write each gradient as a weighted sum of scores. With $A_i=D_i/(\hat{\sigma}+\delta)$, the one-group coefficients are

$$
w_{i,t}^{\mathrm{GRPO}}=\frac{A_i}{G L_i},\qquad
w_{i,t}^{\mathrm{DAPO}}=\frac{A_i}{\sum_j L_j},\qquad
w_{i,t}^{\mathrm{Dr.GRPO}}=\frac{D_i}{GT}.
$$

Double every length within the limit: DAPO halves each token coefficient; Dr. GRPO leaves it unchanged. For binary rewards $\sum_i D_i^2/G=\hat{p}(1-\hat{p})$, so centered mean square peaks at medium difficulty. Standardization brings nondegenerate groups toward unit mean square. This choice is independent of length reduction.

## 4. Pitfalls & Practical Insights

> [!WARNING]
> Never filter on shaped scores. Reject all-correct groups even with unequal lengths. Retain mixed groups even if shaped scores tie, including them in the denominator. Excessive penalties can hurt long reasoning; check accuracy by length.

> [!NOTE]
> Filtering changes the retained prompt mix. Yet with equal group weights and exactly zero rejected updates, global resampling only rescales the expected update by a constant. Token weighting or shaping calls for a new analysis.

## 5. Hands-On Exercises & Self-Check

In 20 use fixed trajectories for filtering, DAPO, Dr. GRPO and length penalties; revisit GSPO and CISPO later. In 21 filter a dictionary on `acc` and train on `score`; for a single tensor use raw variation. `length_window=0` disables penalties. After reserve exhaustion retain unfilled original rows with zero advantages; skip updates if none survive. In 22 divide by `B*G*T`, not the mask sum.

- [20_rlvr_variants.py](../../../exercises/20_rlvr_variants.py) · [Tests](../../../tests/test_20_rlvr_variants.py) · [Reference](../../../reference/20_rlvr_variants.py)
  `informative_groups`, `dapo_loss`, `dr_grpo_loss`, `gspo_loss`, `cispo_loss`, `overlong_penalty`
- [21_dapo_step.py](../../../exercises/21_dapo_step.py) · [Tests](../../../tests/test_21_dapo_step.py) · [Reference](../../../reference/21_dapo_step.py)
  `dapo_step`
- [22_dr_grpo_step.py](../../../exercises/22_dr_grpo_step.py) · [Tests](../../../tests/test_22_dr_grpo_step.py) · [Reference](../../../reference/22_dr_grpo_step.py)
  `dr_grpo_step`

From the repository root, test your implementation:

```bash
export POSTTRAINLAB_TARGET=exercises
bash run-test 20
bash run-test 21
bash run-test 22
```

1. Why not subtract penalties before filtering an all-correct group with one long answer?
2. With shaping disabled and responses unchanged, which reduction changes when only the configured limit rises?

## 6. Further Reading & Navigation

[DAPO](https://arxiv.org/abs/2503.14476) · [Dr. GRPO](https://arxiv.org/abs/2503.20783) · [Qwen2.5-32B recipe](https://github.com/verl-project/verl-recipe/blob/main/dapo/run_dapo_qwen2.5_32b.sh) · [Algorithm Index](../../../ALGORITHMS.md)

[Previous · ch09](ch09_grpo.md) · [Next · ch11](ch11_gspo.md)
