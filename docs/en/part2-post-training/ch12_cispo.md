[简体中文](../../zh/part2-post-training/ch12_cispo.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 12: CISPO: Clip the Weight, Keep the Gradient

## 1. Overview & Core Question

A pivotal token in a correct proof has doubled in probability. Should the next replay still reinforce it? PPO-Clip considers the move large enough. Clipped Importance Sampling Policy Optimization (CISPO), introduced in MiniMax-M1, keeps reinforcing it but limits the importance weight.

## 2. Intuition & Visual Walkthrough

Take an old probability of 0.1, a new probability of 0.2, advantage 3 and upper bound 1.2. Imagine plotting each maximization objective against the new log-probability. Compare the slopes:

```text
ratio = 2
PPO   : min(2 * 3, 1.2 * 3)     -> flat branch -> slope 0
CISPO : detach(1.2) * 3 * log p -> live log p  -> slope 3.6
```

Flip the advantage to −3. PPO picks the more negative value, −6, and its slope is also −6. CISPO gives −3.6. The same mechanism that restores a missing signal can soften an oversized correction in the other direction.

## 3. Core Mathematics & Algorithm

### Follow the Product Rule Through Stop-Gradient

Let $h_{it}=(x_i,y_{i,<t})$ and $\ell_{it}=\log\pi_\theta(y_{it}\mid h_{it})$. Freeze the old policy and advantages. Suppressing indices, set $a=1-\epsilon_{\mathrm{low}}$ and $b=1+\epsilon_{\mathrm{high}}$:

$$
r=e^{\ell-\ell_{\mathrm{old}}},\qquad w=\min(b,\max(a,r)),\qquad
J_{\mathrm{PPO}}=\min(rA,wA).
$$

PPO uses $\nabla_\theta r=r\nabla_\theta\ell$ on its live branch. CISPO uses the objective below instead. The mask $m$ selects actions; $\operatorname{sg}$ returns its input unchanged but has zero backward derivative.

$$
J_{\mathrm{CISPO}}=\mathbb E\left[
\frac{\sum_{i,t}m_{it}\operatorname{sg}(w_{it})A_i\ell_{it}}
{\sum_{i,t}m_{it}}\right].
$$

$$
\nabla_\theta J_{it}
=A_i\ell_{it}\underbrace{\nabla_\theta\operatorname{sg}(w_{it})}_{0}
+w_{it}A_i\nabla_\theta\ell_{it}.
$$

With matched bounds, these are the multipliers of $A\nabla_\theta\ell$ (using the interior convention at equality).

| $A$ | $r$ | PPO-Clip | CISPO |
|---|---|---|---|
| $>0$ | $r<a$ | $r$ | $a$ |
| $>0$ | $a\le r\le b$ | $r$ | $r$ |
| $>0$ | $r>b$ | 0 | $b$ |
| $<0$ | $r<a$ | 0 | $a$ |
| $<0$ | $a\le r\le b$ | $r$ | $r$ |
| $<0$ | $r>b$ | $r$ | $b$ |

With $a>0$, clipping never cuts the gradient path for a nonzero advantage. MiniMax-M1 and the exercises use only an upper cap, equivalent to $a=0$, so tiny ratios stay tiny.

### Sample Once, Update Several Times

```text
ids, mask, old = rollout_without_grad()
scores = verify(ids, mask)
A = (scores - group_mean) / (population_std + 1e-6)
repeat epochs:
    new = replay_log_probs(ids)
    weight = detach(min(exp(new - old), max_ratio))
    loss = -mean_valid(weight * broadcast(A) * new)
    zero_grad(); backward(loss); step()
```

## 4. Pitfalls & Practical Insights

> [!WARNING]
> Without detach, differentiating $rA\ell$ inside the interval adds $rA\ell\nabla_\theta\ell$, potentially reversing the direction. Detaching the whole product cuts the very path you want.

> [!NOTE]
> When the policies match and the interval contains 1, the first policy gradients agree, not necessarily the loss values. Later steps can keep moving the probability. The cap bounds neither the actual ratio nor the full gradient norm.

> [!TIP]
> Ask which policies are compared and what is clipped. DAPO widens PPO's upper tolerance; GSPO clips a length-normalized sequence ratio; CISPO freezes a current-to-old weight. Chapter 17's TIS corrects a different pair: training and inference engines at the same snapshot.

## 5. Hands-On Exercises & Self-Check

- Primary [24_cispo_step.py](../../../exercises/24_cispo_step.py) · [Tests](../../../tests/test_24_cispo_step.py) · [Reference](../../../reference/24_cispo_step.py)
- Revisit [20_rlvr_variants.py](../../../exercises/20_rlvr_variants.py) · [Tests](../../../tests/test_20_rlvr_variants.py) · [Reference](../../../reference/20_rlvr_variants.py)

- `cispo_step`: work independently. Repeat each prompt G times in prompt-major order. Draw every row every step with `torch.multinomial` and the supplied generator. Keep EOS 0, mask later draws. Verify once and reject nonfinite scores before updating.
- Require G at least 2, positive length and epochs, and finite positive temperature. Match temperature in sampling and replay; use FP32 for probabilities, scores and losses. Replay full prefixes once per epoch, reading zero-based token t at `P-1+t`. Return a detached dictionary: `ids`, `mask`, `old_log_probs`, `advantages` are `[B,G,T]` with masked entries zero except ids; `losses` records each pre-step value.
- Exercise 20's `cispo_loss` takes `[N,T]` token inputs; only `new` gets gradients. Compare `informative_groups`, `dapo_loss`, `dr_grpo_loss`, `gspo_loss` and `overlong_penalty` to locate filtering, normalization and length penalties.

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 24
POSTTRAINLAB_TARGET=exercises bash run-test 20
```

**Self-check**

1. Why might a first-epoch slope test miss a clipping bug?
2. For $A<0,r=0.1$, how would a floor of 0.8 differ from an upper cap alone?

## 6. Further Reading & Navigation

[MiniMax-M1](https://arxiv.org/html/2506.13585) · [MiniMax-M2.5](https://huggingface.co/MiniMaxAI/MiniMax-M2.5) · [Algorithm Index](../../../ALGORITHMS.md)

[Previous: 11](ch11_gspo.md) · [Next: 13](ch13_opd.md)
