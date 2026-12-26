[简体中文](../../zh/part2-post-training/ch06_sft_midtraining.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 06 · Mid-Training, SFT and Post-Training Evaluation

## 1. Overview & Core Question

Two programs pass every test. One has a clear boundary check; the other lists dozens of special cases. **Can a pass bit teach the model which one you prefer?** Before choosing an optimizer, ask which distinctions the feedback actually makes.

Demonstrations show how people write. Preference pairs can rank two correct answers. InstructGPT learns a reward model to generalize comparisons to new responses; DPO fits the comparisons directly. A teacher can even supply next-token distributions, but on whose prefixes?

## 2. Intuition & Visual Walkthrough

```text
Pre-Training       Mid-Training       SFT / Cold-Start      RLVR
raw text      ->   long context  ->   tool calls       ->   verified outcomes
                   math + code        error recovery
```

Mid-Training keeps next-token prediction but adapts positional encoding, trains on longer documents and mixes in more math, code and synthetic reasoning. SFT can then demonstrate a tool call, an error and a corrected argument. This order is not mandatory: on-policy distillation can consolidate specialist skills after RL.

Raising single-draw success from 0.1% to 5% takes the chance of seeing a win in 32 independent draws from about 3.2% to 80.6%. That is the first role of a cold start: making good trajectories observable. Its second role survives even with unlimited sampling.

## 3. Core Mathematics & Algorithm

What does the reference preserve?

Fix a prompt $x$. Let $C$ be the passing set, with $p=\pi(C\mid x)$ and $q=\pi_{\mathrm{ref}}(C\mid x)$ strictly between zero and one. Expected binary reward is just $p$. Factor each probability into class mass times conditional probability, then take logs and average:

$$
D_{\mathrm{KL}}(\pi \parallel \pi_{\mathrm{ref}})
=D_{\mathrm{KL}}(\mathrm{Bern}(p) \parallel \mathrm{Bern}(q))
+pD_C+(1-p)D_{C^c},
\qquad D_S=D_{\mathrm{KL}}(\pi(\cdot\mid S) \parallel \pi_{\mathrm{ref}}(\cdot\mid S)).
$$

At fixed $p$, maximizing $p-\beta D_{\mathrm{KL}}$ with positive $\beta$ sets both conditional divergences to zero. Differentiating the remaining Bernoulli term gives the stationarity condition:

$$
1-\beta\log\frac{p^{\star}(1-q)}{q(1-p^{\star})}=0
\quad\Longrightarrow\quad
\frac{p^{\star}}{1-p^{\star}}=e^{1/\beta}\frac{q}{1-q}.
$$

If the reference splits correct solutions 3:1 between two styles, the exact unrestricted sequence optimum still splits them 3:1. As a fixed reference, SFT thus supplies preferences the verifier never expressed. Shared parameters and finite rollouts need not preserve that split.

From likelihood to prefix occupancy

Concatenate $z=(x,y)$ and mark only response targets with $m_t=1$. With $L=\sum_t m_t$, the sequence negative log-likelihood and the textbook’s equal-response loss are

$$
N_\theta=-\sum_t m_t\log\pi_\theta(z_t\mid z_{<t}),\qquad
\mathcal{L}_ {\mathrm{SFT}}=\mathbb{E}_ {(x,y)\sim\mathcal{D}_ {\mathrm{SFT}}}[N_\theta/L].
$$

First remove the length divisor. Write $P$ for demonstrations and $Q$ for the model. Expanding KL Divergence leaves a parameter-independent data entropy. Taking logs of the autoregressive products and summing out each suffix gives, at fixed $x$,

$$
\mathbb{E}_ {P}[N_\theta]-\mathcal{H}(P)
=D_{\mathrm{KL}}(P \parallel Q)
=\sum_t\mathbb{E}_ {h_t\sim d_t^P}
[D_{\mathrm{KL}}(P(\cdot\mid h_t) \parallel Q(\cdot\mid h_t))].
$$

This proves the gradient equivalence of sequence MLE and forward KL. It also exposes the blind spot of teacher forcing: $h_t=(x,y_{<t})$ comes from demonstrations. After inventing a tool name the model may reach a prefix with no training supervision. This exposure bias motivates giving feedback on the student’s own rollouts.

Two averages, one update

Two responses have 1 and 3 targets with mean losses 2 and 4. Equal-response averaging gives 3; the exercises use a global token mean of $(2+12)/4=3.5$. Splitting the batch must not change it.

```text
count = sum(mask[:, 1:])
if count == 0: return zero
optimizer.zero_grad()
for ids, mask in microbatches:
    predictions = actor(ids)[:, :-1].float()
    backward(sum_cross_entropy(predictions, ids[:, 1:], mask[:, 1:]) / count)
optimizer.step()
```

Reliability, coverage and selection

Pass@1 is single-draw success. Use the complement for $k$ independent attempts. Given $c$ passes in $n$ independent draws, averaging over every size-$k$ subset yields an unbiased estimate without enumerating subsets:

$$
\mathrm{Pass@}k=1-(1-p)^k,\qquad
\widehat{\mathrm{Pass@}k}=1-\frac{\binom{n-c}{k}}{\binom{n}{k}}.
$$

For $n=5,c=2,k=3$, only one of ten subsets fails, giving 0.9. But if parsed answers are `B B A A C` and A is correct, Maj@3 selects B. Maj@k uses the mode, not an oracle, to choose an answer.

## 4. Pitfalls & Practical Insights

> [!WARNING]
> A loss mask does not isolate attention. Keep prompts visible but unscored. Packed independent examples also need block-diagonal causal attention to prevent cross-example leakage.

> [!TIP]
> Hold decoding fixed and average per-prompt estimates. Rising mean Pass@1 with falling Pass@k signals lost coverage, not necessarily fewer distinct strategies within a prompt. Chapter 09 explains why.

## 5. Hands-On Exercises & Self-Check

In 06 ignore `-100` after shifting and keep an all-masked zero differentiable. In 07 skip even weight decay on empty batches. In 08 require $1\le k\le n$, use products instead of factorials and return float64 coverage. Vote only on the first $k$ answers, breaking ties by smallest ID.

- [06_masked_sft.py](../../../exercises/06_masked_sft.py) · [Tests](../../../tests/test_06_masked_sft.py) · [Reference](../../../reference/06_masked_sft.py)
  `masked_sft_loss`
- [07_sft_step.py](../../../exercises/07_sft_step.py) · [Tests](../../../tests/test_07_sft_step.py) · [Reference](../../../reference/07_sft_step.py)
  `sft_step`
- [08_post_training_metrics.py](../../../exercises/08_post_training_metrics.py) · [Tests](../../../tests/test_08_post_training_metrics.py) · [Reference](../../../reference/08_post_training_metrics.py)
  `pass_at_k`, `majority_at_k`

From the repository root, test your implementation:

```bash
export POSTTRAINLAB_TARGET=exercises
bash run-test 6
bash run-test 7
bash run-test 8
```

1. Does the 3:1 result follow if SFT only initializes sampling and is not the reference?
2. Why can summing microbatch means change the weight of long responses?

## 6. Further Reading & Navigation

[InstructGPT](https://arxiv.org/abs/2203.02155) · [DPO](https://arxiv.org/abs/2305.18290) · [DeepSeek-V4.1-Flash](https://arxiv.org/html/2609.19969v1#S5.SS1) · [Algorithm Index](../../../ALGORITHMS.md)

[Previous · ch05](../part1-foundations/ch05_nstep_gae.md) · [Next · ch07](ch07_ppo.md)
