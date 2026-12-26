[简体中文](../../zh/part2-post-training/ch07_ppo.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 07 · PPO: How Far Can We Reuse a Rollout?

## 1. Overview & Core Question

Long answers are expensive to generate. Proximal Policy Optimization (PPO) takes several steps on one batch. After the first step those answers no longer come from the current policy. **What can a probability ratio correct, and what would only a fresh rollout reveal?**

## 2. Intuition & Visual Walkthrough

A token sampled at probability 0.10 now has probability 0.13, so $r=1.3$. With tolerance 0.2, PPO takes the smaller of raw and clipped gains. Cover the last column and predict which updates survive:

| $r$ | $A$ | $rA$ | $\mathrm{clip}(r,0.8,1.2)A$ | Local slope |
|---|---|---|---|---|
| 1.3 | 2 | 2.6 | 2.4 | 0 |
| 1.3 | -2 | -2.6 | -2.4 | -2 |
| 0.7 | 2 | 1.4 | 1.6 | 2 |
| 0.7 | -2 | -1.4 | -1.6 | 0 |

All four are outside the band; only two are flat. When a bad action becomes too likely, we still need a corrective gradient. Clipping the ratio alone would erase it.

## 3. Core Mathematics & Algorithm

Why is the local correction strongest at the start?

Write $b=\pi_{\theta_{\mathrm{old}}}$ for the frozen rollout policy and $p=\pi_\theta$ for the learner. At prefix $s_t=(x,y_{<t})$, if $b$ covers the support of $p$, multiply and divide by $b$ inside the action sum:

$$
r_t=\frac{p(y_t\mid s_t)}{b(y_t\mid s_t)},\qquad
\mathbb{E}_ {p}[f]=\mathbb{E}_ {b}[r_tf],\qquad
\nabla_\theta r_t=r_t\nabla_\theta\log p(y_t\mid s_t).
$$

With a frozen advantage as $f$, the unclipped surrogate gives a ratio-weighted score estimate. Initially $r_t=1$, but correct time weighting and an advantage estimate without gradient bias still matter.

Consider a **new** trajectory with a fixed initial distribution and zero terminal value. Discounted old TD residuals telescope: intermediate values cancel, leaving new return minus old initial value. Writing $\bar{A}(s)=\sum_a p(a\mid s)A^b(s,a)$ gives

$$
J(p)-J(b)=\mathbb{E}_ {p}\left[\sum_{t=0}^{T-1}\gamma^t A^b(s_t,a_t)\right],
\quad
L_b=\sum_t\gamma^t\mathbb{E}_{s\sim d_t^b}[\bar{A}(s)].
$$

$$
J(p)-J(b)-L_b=\sum_t\gamma^t\sum_s(d_t^p(s)-d_t^b(s))\bar{A}(s).
$$

Both factors vanish at the rollout policy, so for smooth finite-horizon policies with exact advantages the error is locally second order. If newly common prefixes have worse local advantages, the old batch can be optimistic. There is no observed ratio to clip on a missing prefix.

One-sided clipping and the joint objective

$$
F(r,A)=\min(rA,\mathrm{clip}(r,1-\epsilon,1+\epsilon)A).
$$

Positive advantages give $A\min(r,1+\epsilon)$; negative ones reverse the inequality and give $A\max(r,1-\epsilon)$. The plateau gradient is zero, the active gradient is $rA\nabla_\theta\log p$, and the generalized gradient at a kink is their convex hull. This lower-bounds the unclipped sample gain, not the true return.

The textbook reward-level KL version maximizes this valid-token mean, with $V^{\star}$ denoting a frozen regression target here:

$$
\mathbb{E}_ {t}[F(r_t,\hat{A}_ {t})-c_1(V_\phi(s_t)-V_t^{\star})^2+c_2\mathcal{H}(p_t)],
\qquad V_t^{\star}=V_t^{\mathrm{old}}+A_t^{\mathrm{raw}}.
$$

The exercises additionally clip the critic: set $v_c=v_0+\mathrm{clip}(v-v_0,-\epsilon,\epsilon)$ and minimize $\frac{1}{2}\max((v-V^{\star})^2,(v_c-V^{\star})^2)$. Taking the smaller gain and larger error both discount apparent improvements.

Full-vocabulary entropy $\mathcal{H}(p)=-\sum_v p(v)\log p(v)$ encourages exploration. Write $g=\nabla_\theta\log p$. Since $\mathbb{E}_ {p}[g]=\nabla_\theta 1=0$, the product rule gives $\nabla_\theta\mathcal{H}=-\mathrm{Cov}_p(\log p,g)$. Entropy is task-blind; too much can dilute successful trajectories.

k1/k2/k3 Estimator: Right value, right gradient?

The reference $q=\pi_{\mathrm{ref}}$ stays fixed across batches. At a fixed prefix with shared positive support, set $u=q/p$ and $\ell=-\log u$:

$$
k_1=\ell,\qquad k_2=\frac{1}{2}\ell^2,\qquad k_3=u-1-\log u.
$$

A draw of $k_1$ can be negative; $k_2$ is a local quadratic approximation. Since $\log u\le u-1$ and $\mathbb{E}_ {p}[u]=1$, $k_3$ is nonnegative and, like $k_1$, unbiased for the value of $D_{\mathrm{KL}}(p \parallel q)$. Yet with the draw fixed, $\nabla_\theta u=-ug$, hence

$$
\mathbb{E}_ {p}[\nabla_\theta k_3]=\mathbb{E}_ {p}[(1-u)g]=-\mathbb{E}_ {q}[g]
=\nabla_\theta D_{\mathrm{KL}}(q \parallel p).
$$

$$
\nabla_\theta D_{\mathrm{KL}}(p \parallel q)=\mathbb{E}_p[(\ell+1)g]=\mathbb{E}_p[\ell g].
$$

The difference is whether the sampling probabilities are differentiated. Adding $\beta k_3$ directly to the loss gives the first expected gradient on fresh draws. Subtracting $\beta\log(b/q)$ from rollout rewards and freezing them uses a log-ratio as a score weight at collection. Later epochs need reweighting to estimate current action expectations.

```text
b, v0 = snapshot(actor, critic)
ids, mask, log_b = sample_without_grad(b)
reward = -beta * (log_b - log_ref)
add_terminal_scores(reward, mask)
raw = masked_GAE(reward, v0, gamma, lambda, bootstrap)
target = freeze(v0 + raw)
A = freeze(whiten_valid(raw, eps=1e-8))
repeat epochs:
    log_p, v, entropy = replay_same_tokens(actor, critic, ids)
    minimize(-mean_valid(F(exp(log_p-log_b), A)) + c1*value_loss - c2*entropy)
```

## 4. Pitfalls & Practical Insights

> [!WARNING]
> Clipping removes only a direct incentive. Other tokens, shared parameters and regularizers can still move probabilities. Track outside-band and flattened fractions separately; neither enforces a hard trust region.

> [!TIP]
> Build critic targets before whitening actor advantages with the valid-token population standard deviation. Match temperatures for sampling, replay and reference scoring. Freeze old log-probs for the batch, not just one epoch.

## 5. Hands-On Exercises & Self-Check

In 09 check strict bounds against the table and give forbidden tokens zero entropy contribution. In 10 use `expm1` against cancellation and score only the last valid position. In 11 update the full batch each epoch, including the first EOS. With `bootstrap_truncated`, ignore scores on EOS-free rows and bootstrap from the old value after the final action. In 12 enumerate the vocabulary and compare values and gradients separately.

- [09_ppo.py](../../../exercises/09_ppo.py) · [Tests](../../../tests/test_09_ppo.py) · [Reference](../../../reference/09_ppo.py)
  `ppo_policy_loss`, `ppo_value_loss`, `masked_entropy`, `clip_fractions`
- [10_kl_estimators.py](../../../exercises/10_kl_estimators.py) · [Tests](../../../tests/test_10_kl_estimators.py) · [Reference](../../../reference/10_kl_estimators.py)
  `sampled_kl`, `shape_token_rewards`
- [11_ppo_step.py](../../../exercises/11_ppo_step.py) · [Tests](../../../tests/test_11_ppo_step.py) · [Reference](../../../reference/11_ppo_step.py)
  `ppo_step`
- [12_kl_gradients.py](../../../exercises/12_kl_gradients.py) · [Tests](../../../tests/test_12_kl_gradients.py) · [Reference](../../../reference/12_kl_gradients.py)
  `kl_objectives`, `reward_kl_surrogate`

From the repository root, test your implementation:

```bash
export POSTTRAINLAB_TARGET=exercises
bash run-test 9
bash run-test 10
bash run-test 11
bash run-test 12
```

1. Why does $r=1.3,A=-2$ retain a gradient without guaranteeing reentry into the band?
2. In enumerated $k_3$, what changes if you freeze the denominator $p$ as well as the outer sampling weights?

## 6. Further Reading & Navigation

[PPO](https://arxiv.org/abs/1707.06347) · [Truly Proximal Policy Optimization](https://arxiv.org/abs/1903.07940) · [Algorithm Index](../../../ALGORITHMS.md)

[Previous · ch06](ch06_sft_midtraining.md) · [Next · ch08](ch08_dpo.md)
