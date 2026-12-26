[简体中文](../../zh/part2-post-training/ch14_mopd.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 14 · Multi-Teacher On-Policy Distillation (MOPD)

## 1. Overview & Core Question

Math has symbolic grading, code has tests, and open questions may need judges. In joint RL, reward scale, noise and response length can let one task dominate. Multi-Teacher On-Policy Distillation (MOPD) separates the stages: train specialists in their own environments with their own rewards, then have each grade a shared student's work.

The textbook cites a DeepSeek-V4.1-Flash stage consolidating over 40 specialists through full-vocabulary OPD. Even if every teacher scores in the same units, **do equal prompt counts imply equal influence?**

## 2. Intuition & Visual Walkthrough

```text
                  student rollout       selected teacher
math   (50%)  ->     100 actions    ->       math
code   (50%)  ->     900 actions    ->       code
                  1000 total
```

Take one rollout each. Average within responses first and each gets half the weight. Flatten the actions and code gets 90%. These are averaging coefficients, not shares of the gradient norm. Opposing directions can even cancel.

## 3. Core Mathematics & Algorithm

### Route Before Taking Expectations

Draw tasks from $P(x,d)=P(d)P(x\mid d)$. Freeze each specialist $q_d$ and let the student $p=\pi_\theta$ generate the completion. Total expectation gives

$$
\mathcal{L}_ {d}=\mathbb{E}_ {x\mid d}D_{\mathrm{KL}}(p(\cdot\mid x) \parallel q_d(\cdot\mid x)),\qquad
\mathcal{L}=\sum_{d=1}^M P(d)\mathcal{L}_d.
$$

With fixed mixture and within-domain sampling, differentiate term by term. Reuse $S_t=\nabla_\theta\log p(y_t\mid h_t)$ and set $r_u^{(d)}=\log q_d(y_u\mid h_u)-\log p(y_u\mid h_u)$. The minus sign comes from minimizing positive KL:

$$
\nabla_\theta\mathcal{L}
=-\sum_d P(d)\mathbb{E}_ {x\mid d,\thinspace y\sim p}
\left[\sum_t S_t\sum_{u=t}^{|y|} r_u^{(d)}\right].
$$

Local approximations are common. With full logits, differentiate the vocabulary reverse KL at each fixed prefix. With only selected-action scores, follow the procedure below. Neither includes the future credit above.

```text
sample (domain, prompt); generate with old student
route each row to its specialist on the same prefixes
A = detach(selected_teacher_logp - old_student_logp)
zero non-actions; use A in the local ascent surrogate
```

### How the Denominator Changes the Mix

Let $g_{it}$ be a per-action loss gradient, $L_i>0$ the valid length and $H_i=\sum_t g_{it}$. We are comparing reductions, not claiming both estimate the original sequence objective without bias.

$$
\hat{G}_ {\mathrm{seq}}=\frac{1}{N}\sum_i\frac{H_i}{L_i},
\qquad
\mathbb{E}[\hat{G}_{\mathrm{seq}}]=\sum_d P(d)\mathbb{E}[H_i/L_i\mid d].
$$

Token averaging is a ratio of random sums. Define $\bar{L}_d=\mathbb{E}[L_i\mid d]$ and $\bar{g}_d=\mathbb{E}[H_i\mid d]/\bar{L}_d$. For i.i.d. samples with finite means, divide both sums by N and apply the law of large numbers:

$$
\hat{G}_{\mathrm{tok}}=\frac{\sum_i H_i/N}{\sum_i L_i/N}
\xrightarrow{p}\sum_d
\frac{P(d)\bar{L}_d}{\sum_j P(j)\bar{L}_j}\bar{g}_d.
$$

Each domain's sampling share is multiplied by its mean length relative to the overall mean. If length tracks difficulty, even within a domain $\mathbb{E}[H_i/L_i\mid d]$ may differ from $\bar{g}_d$. Adjusting domain shares alone cannot remove within-domain length weighting.

## 4. Pitfalls & Practical Insights

> [!WARNING]
> Routing is not averaging. Suppose specialists give log-probs −1 and −7 and the old student gives −3. Selecting the first yields +2; averaging log-probs yields −1, reversing the update.

> [!TIP]
> Track valid lengths, gaps and gradient norms by domain. Larger initial gaps can raise variance. If $\nabla\mathcal{L}_a^\top\nabla\mathcal{L}_b<0$, a small descent step on a increases b's loss to first order. Test problems requiring both math and code alongside single-domain benchmarks.

> [!NOTE]
> Include specialist training in total FLOPs. In the study cited below, external teachers did not consistently beat direct GRPO at matched total compute; reusing the student's GRPO checkpoints improved efficiency within distillation. Those are different accounting boundaries.

## 5. Hands-On Exercises & Self-Check

- Revisit [25_distillation.py](../../../exercises/25_distillation.py) · [Tests](../../../tests/test_25_distillation.py) · [Reference](../../../reference/25_distillation.py)

Focus on `mopd_token_advantages`. The old scores are `[B,T]`, `teacher` contains selected-token scores `[B,D,T]`, and `teacher_ids` is an integer vector `[B]`. Read only `teacher[i, teacher_ids[i], :]` per row, subtract the old student, zero non-actions using the boolean mask and return detached `[B,T]`. Test indexing with identical prefixes routed differently.

After selection the result should match `opd_token_advantages`. Compare the suffix sums in `opd_sequence_advantages`, sampled and vocabulary branches of `opd_reverse_kl`, and outcome mixing in `hybrid_advantages`. Teacher selection, credit assignment and reward mixing are separate decisions.

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 25
```

**Self-check**

1. If code is nine times longer on average, what sampling mix equalizes long-run token shares?
2. Why might strong individual scores fail to predict cross-domain performance?

## 6. Further Reading & Navigation

[DeepSeek-V4.1-Flash](https://arxiv.org/html/2609.19969v1) · [Distillation vs. GRPO compute](https://arxiv.org/html/2611.08453) · [Algorithm Index](../../../ALGORITHMS.md)

[Previous: 13](ch13_opd.md) · [Next: 15](ch15_data_curriculum.md)
