[简体中文](../../zh/part2-post-training/ch09_grpo.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 09 · GRPO: Several Attempts at One Prompt

## 1. Overview & Core Question

A score of 0.6 might be outstanding on a hard problem and poor on an easy one. PPO trains a critic to estimate prefix value. Group Relative Policy Optimization (GRPO) asks instead: **how did other attempts by this policy on this prompt fare?** It saves critic memory and training at the cost of repeated generation and coarse credit assignment.

## 2. Intuition & Visual Walkthrough

Sample four answers for one prompt. Only the first passes. Compare three transformations, ignoring numerical stabilizers:

```text
reward               1        0        0        0
minus group mean    .75     -.25     -.25     -.25
GRPO               1.732   -0.577   -0.577   -0.577
RLOO               1.000   -0.333   -0.333   -0.333
```

For the first answer the other three average zero. For the second they average one third. GRPO uses the same mean and standard deviation for all four. Matching signs in these rows does not imply matching weights across prompts.

## 3. Core Mathematics & Algorithm

What does local standardization amplify?

For a given $x$, draw $G$ independent responses from $b=\pi_{\theta_{\mathrm{old}}}$ and verify them to obtain $R_i$. Use the population standard deviation and broadcast to valid tokens:

$$
\bar{R}=\frac{1}{G}\sum_i R_i,\quad
\hat{\sigma}^2=\frac{1}{G}\sum_i(R_i-\bar{R})^2,\quad
\hat{A}_{i,t}=\hat{A}_i=\frac{R_i-\bar{R}}{\hat{\sigma}+\delta}.
$$

Binary rewards satisfy $R_i^2=R_i$, so $\hat{\sigma}^2=\hat{p}-\hat{p}^2$ with $\hat{p}=\bar{R}$. For a mixed group and negligible $\delta$,

$$
\hat{A}_ {\mathrm{pass}}=\sqrt{\frac{1-\hat{p}}{\hat{p}}},\qquad
\hat{A}_{\mathrm{fail}}=-\sqrt{\frac{\hat{p}}{1-\hat{p}}}.
$$

A lone success receives $\sqrt{G-1}$. This amplifies a rare win **once observed**. All-pass and all-fail groups have zero numerators; a stabilizer cannot create contrast, though an additional KL term can remain active.

From response advantage to token gradient

At each sampled prefix write $r_{i,t}=\pi_\theta/b$ and $u_{i,t}=\pi_{\mathrm{ref}}/\pi_\theta$. Using Chapter 07’s one-sided clipping, maximize

$$
F(r,A)=\min(rA,\mathrm{clip}(r,1-\epsilon,1+\epsilon)A),\quad
k_3(u)=u-1-\log u.
$$

$$
J=\mathbb{E}\left[\frac{1}{G}\sum_i\frac{1}{L_i}\sum_{t=1}^{L_i}
\left(F(r_{i,t},\hat{A}_ {i})-\beta k_3(u_{i,t})\right)\right].
$$

At collection, ignoring KL, $\nabla_\theta r=r\nabla_\theta\log\pi_\theta$ gives a score coefficient of $\hat{A}_i/(G L_i)$ per token. With equal advantage a correct 20-token answer gets five times the reinforcement per token of a correct 100-token one. Conversely a long failure is penalized less per token. This is length bias, not evidence of locating the mistaken step.

```text
old = snapshot(actor)
responses, mask, log_old = sample_groups(old, prompts, G)
A = freeze(standardize_per_prompt(verify(responses, mask)))
repeat epochs:
    log_new = replay(actor, prompts, responses)
    gain = F(exp(log_new - log_old), A[..., None])
    if beta > 0: gain -= beta * k3(exp(log_ref - log_new))
    minimize(-mean(masked_mean_per_response(gain, mask)))
```

RLOO and REINFORCE++: Separate centering from scaling

RLOO excludes the current answer from its baseline. For $G>1$, subtract its score from the total:

$$
b_{-i}=\frac{G\bar{R}-R_i}{G-1},\qquad
R_i-b_{-i}=\frac{G}{G-1}(R_i-\bar{R}).
$$

With conditionally independent on-policy draws and **summed** sequence log-probs, $g_i=\nabla_\theta\log\pi_\theta(y_i\mid x)$ is independent of the baseline, so $\mathbb{E}[b_{-i}g_i\mid x]=\mathbb{E}[b_{-i}\mid x]\nabla_\theta 1=0$. RLOO is unbiased; inclusive centering alone scales the expected gradient by $(G-1)/G$. Dividing by random length or local standard deviation invalidates this argument.

- REINFORCE++-Baseline centers per prompt and standardizes over all responses together, preserving relative scales. Exercise 15 adds $\beta(\log\pi_\theta-\log\pi_{\mathrm{ref}})^2/2$ to the loss.
- Plain REINFORCE++ subtracts k1 penalties in token rewards, adds the final score, computes undiscounted suffix sums and whitens across valid tokens. No group centering is required, so $G=1$ works.

Why sampling and coverage can disagree

For success rate $p$, subtract all-pass and all-fail probabilities. With $B$ generations, multiply by the number of fresh groups to obtain the expected mixed count:

$$
q_G(p)=1-p^G-(1-p)^G,\qquad
\mathbb{E}[N_{\mathrm{mixed}}]=\lfloor B/G\rfloor\mathbb{E}_x[q_G(p_x)].
$$

With $B=32,p=0.5$, $G=2$ yields 8 mixed groups in expectation versus 7 for $G=4$. Better odds per prompt need not mean more contrasts. Now consider the increasing function $f_k(p)=1-(1-p)^k$, concave for $k>1$:

$$
\mathbb{E}_x[f_k(p_x)]\le f_k(\mathbb{E}_x[p_x]),\qquad
\Delta\mathrm{Pass@}k\approx\mathbb{E}_x[k(1-p_x)^{k-1}\Delta p_x].
$$

Move two prompts from $(0.4,0.4)$ to $(0.9,0)$. Mean Pass@1 rises from 0.4 to 0.45 but Pass@2 falls from 0.64 to 0.495. Under fixed independent decoding a reversal requires regression somewhere, not necessarily less within-prompt diversity. Near zero success, marginal coverage gain approaches $k$ precisely as mixed groups disappear.

## 4. Pitfalls & Practical Insights

> [!WARNING]
> Audit rare wins. With sensitivity $s$, false-positive rate $\alpha$ and true pass rate $p$, the false fraction among recorded passes is $\alpha(1-p)/(sp+\alpha(1-p))$. For fixed positive $\alpha$ it approaches one on very hard prompts.

> [!TIP]
> A late arithmetic error penalizes the correct prefix too. Track mixed rate, response lengths and verifier errors separately from mean reward.

## 5. Hands-On Exercises & Self-Check

In 15 compare reduction axes. In 16 freeze old probabilities but differentiate the current branch in k3. In 17 take one unclipped step. In 18 reuse returns without a second KL. In 19 contrast drawing fresh prompts after rejection with retrying the same one: the former reweights by mixed probability; the latter preserves prompt weights but may never finish.

- [15_grpo.py](../../../exercises/15_grpo.py) · [Tests](../../../tests/test_15_grpo.py) · [Reference](../../../reference/15_grpo.py)
  `group_advantages`, `grpo_loss`, `rloo_advantages`, `rloo_loss`, `reinforce_plus_plus_advantages`, `reinforce_plus_plus_loss`, `reinforce_plus_plus_baseline_advantages`, `reinforce_plus_plus_baseline_loss`
- [16_grpo_step.py](../../../exercises/16_grpo_step.py) · [Tests](../../../tests/test_16_grpo_step.py) · [Reference](../../../reference/16_grpo_step.py)
  `grpo_step`
- [17_rloo_step.py](../../../exercises/17_rloo_step.py) · [Tests](../../../tests/test_17_rloo_step.py) · [Reference](../../../reference/17_rloo_step.py)
  `rloo_step`
- [18_reinforce_pp_step.py](../../../exercises/18_reinforce_pp_step.py) · [Tests](../../../tests/test_18_reinforce_pp_step.py) · [Reference](../../../reference/18_reinforce_pp_step.py)
  `reinforce_pp_step`
- [19_group_sampling.py](../../../exercises/19_group_sampling.py) · [Tests](../../../tests/test_19_group_sampling.py) · [Reference](../../../reference/19_group_sampling.py)
  `sampling_stats`, `filter_gradients`

From the repository root, test your implementation:

```bash
export POSTTRAINLAB_TARGET=exercises
bash run-test 15
bash run-test 16
bash run-test 17
bash run-test 18
bash run-test 19
```

1. For $G=2$, what factor separates RLOO from inclusive centering?
2. Why can’t a larger weight on lone successes rescue all-fail groups?

## 6. Further Reading & Navigation

[DeepSeekMath](https://arxiv.org/html/2402.03300#S4.SS1) · [ScaleRL](https://arxiv.org/html/2510.13786#S5) · [Yue et al.](https://arxiv.org/abs/2504.13837) · [Verifier errors](https://arxiv.org/html/2605.25252v1) · [OpenRLHF](https://openrlhf.readthedocs.io/en/latest/agent_training.html) · [Algorithm Index](../../../ALGORITHMS.md)

[Previous · ch08](ch08_dpo.md) · [Next · ch10](ch10_dapo_drgrpo.md)
