[简体中文](../../zh/part2-post-training/ch13_opd.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 13 · On-Policy Distillation (OPD)

## 1. Overview & Core Question

A teacher solves a problem algebraically. The student starts by drawing an auxiliary line. Offline SFT on the algebraic solution never shows what to do after drawing that line. This is one source of exposure bias. OPD lets the student generate, then asks a frozen teacher to score each step on the student's path.

Separate two questions: **Who supplies the prefixes? Which way does KL compare the distributions?** Even with student prefixes and reverse KL, local imitation and optimizing the whole path differ.

## 2. Intuition & Visual Walkthrough

Suppose a tool observation interrupts three student actions. Use teacher minus student log-probability as the immediate signal and leave the observation unscored:

```text
position       action 1   observation   action 2   action 3
mask               1           0            1          1
local gap          0           0           -2         +0.5
reward-to-go      -1.5         0           -1.5       +0.5
```

Both models agree on the first action, yet the student struggles downstream. A local update corrects later choices; sequence credit also penalizes entry on this sample. One trace does not prove the entry is bad. Its expected downstream cost matters.

## 3. Core Mathematics & Algorithm

### Two Expectations

Fix a prompt $x$. Write $p=\pi_\theta$ for the student, $q$ for the teacher and $h_t=(x,y_{<t})$. The factorization $p(y\mid x)=\prod_t p(y_t\mid h_t)$ holds for both models. Hence:

$$
D_{\mathrm{KL}}(q \parallel p)=C_q-\mathbb{E}_{y\sim q}\sum_t\log p(y_t\mid h_t),
$$

$$
J=-D_{\mathrm{KL}}(p \parallel q)=\mathbb{E}_{y\sim p}\sum_t r_t,\qquad
r_t=\log q(y_t\mid h_t)-\log p(y_t\mid h_t).
$$

The first constant is independent of the student, so minimizing the first expression gives SFT on teacher samples. Forward KL favors coverage: missing a positive-mass teacher answer can cost arbitrarily much. Maximizing negative reverse KL instead penalizes student mass on answers the teacher nearly rules out. A limited student can focus on a subset of modes. Average over the prompt pool last.

### Why Does the Exact Gradient Look Ahead?

Write $S_t=\nabla_\theta\log p(y_t\mid h_t)$. Apply the product rule to $\sum_y p(y)\log(q(y)/p(y))$. With a frozen teacher the internal derivative cancels in expectation:

$$
-\sum_y p(y)\nabla_\theta\log p(y)
=-\nabla_\theta\sum_y p(y)=0.
$$

What remains differentiates the sampling distribution. Substituting $\nabla_\theta p(y)=p(y)\sum_t S_t$ gives $\sum_{t,u}\mathbb{E}[S_t r_u]$. For $u<t$, conditioning on the prefix fixes $r_u$, continuations sum to one, and

$$
\mathbb{E}[S_t\mid h_t]=\sum_v\nabla_\theta p(v\mid h_t)=0.
$$

Thus only past terms disappear. The current action changes future prefixes:

$$
\nabla_\theta J=\mathbb{E}_ {y\sim p}\left[\sum_t S_t\sum_{u=t}^{|y|}r_u\right].
$$

Instead freeze the old student's prefix distribution $d_{\mathrm{old}}$ and maximize only next-token negative KL. The same normalization proof now runs over one vocabulary:

$$
\nabla_\theta\mathbb{E}_ {h_t\sim d_{\mathrm{old}}}
[-D_{\mathrm{KL}}(p(\cdot\mid h_t) \parallel q(\cdot\mid h_t))]
=\mathbb{E}_ {h_t\sim d_{\mathrm{old}},\thinspace y_t\sim p}[S_t r_t].
$$

PPO can freeze prefixes yet retain future effects through exact advantages. Here the credit itself is immediate. Summing the vocabulary removes conditional sampling noise; refreshing rollouts changes coverage. Neither restores future credit.

### From Local Credit to Hybrid Training

```text
sample tasks and roll out the old student
score the same action tokens under old student and frozen teacher
local = detach(teacher_logp - old_logp)
credit = local  or  centered_outcome[:, None] + weight * local
maximize masked PPO, DAPO or CISPO gain with this credit
```

Outcome-only GRPO shares one advantage across a completion. OPD pinpoints disagreement. For context self-distillation, freeze a student copy and give only that teacher a solution or error trace $c$. It scores $\log q(y_t\mid x,c,y_{<t})$ while the student keeps its ordinary inputs.

## 4. Pitfalls & Practical Insights

> [!WARNING]
> Teacher preference is not correctness. A weak geometry teacher may suppress a valid construction. Audit high-disagreement answers with an independent verifier before balancing RLVR and OPD.

> [!TIP]
> The sampled loss can be negative. For selected student and teacher log-probs $s,t$, the ratio $e^{s-\mathrm{sg}(s)}$ equals one forward but supplies $\nabla_\theta s$ backward. Substituting a constant disconnects the graph; differentiating $s-t$ directly loses the disagreement weight.

## 5. Hands-On Exercises & Self-Check

- Primary [25_distillation.py](../../../exercises/25_distillation.py) · [Tests](../../../tests/test_25_distillation.py) · [Reference](../../../reference/25_distillation.py)
- Primary [26_opd_step.py](../../../exercises/26_opd_step.py) · [Tests](../../../tests/test_26_opd_step.py) · [Reference](../../../reference/26_opd_step.py)

Exercise 25 uses a `[B,T]` mask. Only actions contribute to losses or credit.

- `opd_reverse_kl`: align `[B,T,V]` logits and freeze the teacher. With `ids`, average `exp(s - s.detach()) * (s - t).detach()` over valid positions. Without ids, compute $\sum_v p_v(\log p_v-\log q_v)$ exactly per prefix before averaging.
- `opd_token_advantages` returns teacher minus old student. `opd_sequence_advantages` sums backward, zeroing observations without resetting the trace. `mopd_token_advantages` selects a teacher per row for local gaps. `hybrid_advantages` broadcasts already centered `[B]` outcomes and adds weighted local credit. All four return detached `[B,T]` with non-actions zero.
- `opd_step` implements one local update independently of exercise 25. Require T at least 1 and finite positive temperature. Sample without gradients via `torch.multinomial` on every row every step with the supplied generator. Keep EOS 0 and mask later draws. Replay prompt plus response in one differentiable pass, using `P-1+t` for zero-based token t. Score identical prefixes under teacher `no_grad`. Divide only student logits by temperature, both for sampling and replay.
- Use FP32 probabilities, scores and loss. Freeze `A = t - s.detach()` and minimize the valid-token mean of `-exp(s - s.detach()) * A`. Clear gradients before backward, step once, and return detached `(ids, mask, loss)` with two `[B,T]` tensors and the pre-step scalar.

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 25
POSTTRAINLAB_TARGET=exercises bash run-test 26
```

**Self-check**

1. When can a zero local gap still yield negative sequence credit?
2. Why does exact per-prefix KL still miss part of the sequence gradient?

## 6. Further Reading & Navigation

[On-Policy Distillation of Language Models](https://arxiv.org/html/2306.13649) · [Algorithm Index](../../../ALGORITHMS.md)

[Previous: 12](ch12_cispo.md) · [Next: 14](ch14_mopd.md)
