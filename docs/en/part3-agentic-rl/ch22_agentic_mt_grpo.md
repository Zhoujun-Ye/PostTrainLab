[简体中文](../../zh/part3-agentic-rl/ch22_agentic_mt_grpo.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 22 · Multi-Turn GRPO, DAPO, and GSPO

## 1. Overview & Core Question

A two-token query finds the crucial clue. Eight tokens of reasoning follow. The final answer passes. **Which decision earned the reward, and which one gets most of the update weight?** These are different questions. Observation Masking chooses eligible tokens, advantage assignment gives them signed credit, and the reduction decides how that credit is weighted.

## 2. Intuition & Visual Walkthrough

```mermaid
flowchart TD
 X["Same task and snapshot"] --> A["Query: 2 action tokens"] --> O["Tool log: 100 tokens"] --> B["Reason: 8 action tokens"] --> R["Pass: 1"]
 X --> C["Guess: 2 action tokens"] --> F["Fail: 0"]
 R --> G["Center within group"]
 F --> G
 G --> D["DAPO: 12 action tokens"]
 G --> S["Turn GSPO: 3 action turns"]
```

The centered advantages are $+1/2$ and $-1/2$. At the old policy, before discounting, sum the coefficients of the action log-probabilities within each turn. The 100-token log contributes to neither denominator.

Turn | Token mean | Equal turn mean
---|---:|---:
Query | $2/24$ | $1/6$
Reason | $8/24$ | $1/6$
Guess | $-2/24$ | $-1/6$

Token averaging gives reasoning four times the query's coefficient mass. Turn averaging removes this Length Bias within the episode, but neither rule knows that the query was pivotal. The winning episode still gets two of three turn slots.

## 3. Core Mathematics & Algorithm

### From rollout to masked DAPO

1. Freeze $\pi_{\theta_{\mathrm{old}}}$. Reset the sandbox per attempt and collect $G$ attempts per prompt. Mark sampled tokens 1 and injected tokens 0. Stop at submission, turn limit or context limit, then verify the final state.
2. Remove infrastructure faults before computing statistics. Dynamic Sampling skips groups with no outcome variation. On retained groups use $\hat{A}_i=R_i-\bar{R}$ with $\bar{R}$ the valid group mean. Some GRPO variants additionally divide by group standard deviation.
3. Hold the old scores and advantages fixed across update epochs. Recompute new scores with the full prefix, including tool output. For retained trajectories define

$$
N_i=\sum_t m_{i,t},\qquad
r_{i,t}=\frac{\pi_\theta(z_{i,t}\mid z_{i,<t})}
{\pi_{\theta_{\mathrm{old}}}(z_{i,t}\mid z_{i,<t})}.
$$

$$
f(r,A)=\min\left(rA,\mathrm{clip}(r,1-\epsilon_{\mathrm{low}},1+\epsilon_{\mathrm{high}})A\right).
$$

$$
\hat{J}_ {\mathrm{DAPO}}=\frac{\sum_{i,t}m_{i,t}f(r_{i,t},\hat{A}_i)}{\sum_i N_i}.
$$

Maximize this batch surrogate or minimize its negative. For positive advantage the upper cap limits further gains; for negative advantage the lower floor limits gains from suppressing the action. Clip-Higher uses $\epsilon_{\mathrm{high}}>\epsilon_{\mathrm{low}}$ to leave more room for promising rare actions to grow.

### Length and credit dilution

At $\theta=\theta_{\mathrm{old}}$, $r=1$ is inside the clip interval and $\nabla_\theta r=r\nabla_\theta\log\pi_\theta$. Let $a_{i,k}$ denote action positions in turn $k$, $n_{i,k}$ their count, and $g_{i,k}$ their summed score vector at this point:

$$
g_{i,k}=\sum_{t\in a_{i,k}}\nabla_\theta\log\pi_\theta(z_{i,t}\mid z_{i,<t}),
\qquad
\nabla_\theta\hat{J}_ {\mathrm{DAPO}}\big|_ {\theta_{\mathrm{old}}}
=\frac{\sum_i\hat{A}_ {i}\sum_k g_{i,k}}{\sum_j N_j}.
$$

The scalar mass grows with length, but vectors may cancel. A separate problem persists even at equal lengths. Suppose only turn $k^{\star}$ is informative. Drop the episode index and separate the unnormalized contribution:

$$
\hat{g}=\hat{A} g_{k^{\star}}+\sum_{k\ne k^{\star}}\hat{A} g_k.
$$

Assume the other terms have mean zero, the centered terms are mutually uncorrelated, and each irrelevant turn has variance $\sigma_{\mathrm{noise}}^2$. Only the pivotal term contributes to $\mu=\mathbb{E}[\hat{g}]$, but expanding the squared norm leaves every diagonal variance:

$$
\mathbb{E}[\Vert\hat{g}-\mu\Vert_2^2]=\sigma_{\mathrm{sig}}^2+(T-1)\sigma_{\mathrm{noise}}^2,
\quad
\mathrm{SNR}=\frac{\Vert\mu\Vert_2}{\sqrt{\sigma_{\mathrm{sig}}^2+(T-1)\sigma_{\mathrm{noise}}^2}}.
$$

For fixed signal and positive constant noise this falls as $1/\sqrt{T}$. Correlated turns need covariance terms. On an individual failed run even an excellent first query receives negative credit.

### One clip per turn

GSPO can pool over all action tokens in a sequence. The turn variant instead exponentiates the mean log ratio within each nonempty turn:

$$
s_{i,k}=\exp\left(\frac{1}{n_{i,k}}\sum_{t\in a_{i,k}}\log r_{i,t}\right)
=\left(\prod_{t\in a_{i,k}}r_{i,t}\right)^{1/n_{i,k}}.
$$

The derivative of the exponential supplies $s_{i,k}$; the old log-probability has zero derivative. For $T_i$ nonempty turns this yields

$$
\nabla_\theta s_{i,k}=\frac{s_{i,k}}{n_{i,k}}\sum_{t\in a_{i,k}}\nabla_\theta\log\pi_\theta(z_{i,t}\mid z_{i,<t}),
\qquad
\hat{J}_ {\mathrm{GSPO}}=\frac{\sum_{i,k} f(s_{i,k},\hat{A}_i)}{\sum_i T_i}.
$$

Ratios 2 and 0.5 give $s=1$: a turn can escape clipping even if both tokens individually lie outside the interval. The geometric mean is length-normalized, not the joint likelihood ratio. The factor $1/n_{i,k}$ explains the equal turn weights in the table.

### The value of a query

For undiscounted terminal reward, condition on the next reply:

$$
Q^\pi(h,a)=\sum_o P_{\mathcal{E}}(o\mid h,a)V^\pi(h,a,o).
$$

A policy that ignores the diagnostic cannot benefit from asking. Improve the continuation policy and the same query can outrank a direct guess. Branches finished by a stronger teacher estimate a different continuation value. Neither a different clip unit nor a longer log resolves this distinction.

## 4. Pitfalls & Practical Insights

> [!WARNING]
> **Turn-Level Discounting** multiplies terminal credit by $\gamma_{\mathrm{turn}}^{T_i-k}$ for one-based turns. At 0.8 the first of six turns retains only $0.8^5\approx0.328$. Discounting favors proximity, not causal importance. No discount revives an all-zero centered group.

> [!NOTE]
> A worker crash and an agent spending its budget on retries can both truncate a log. Only the first is an infrastructure fault. Dropping the second hides the cost of delay and changes the group baseline.

> [!TIP]
> **Task Weighting** depends on the reduction. With equal absolute advantages and equal prompt counts, domains generating 900 and 100 action tokens get 90% and 10% of token coefficient mass. Log absolute mass after filtering, not just prompt counts.

## 5. Hands-On Exercises & Self-Check

[34_agentic_objectives.py](../../../exercises/34_agentic_objectives.py) · [Tests](../../../tests/test_34_agentic_objectives.py) · [Reference](../../../reference/34_agentic_objectives.py)

[35_agentic_diagnostics.py](../../../exercises/35_agentic_diagnostics.py) · [Tests](../../../tests/test_35_agentic_diagnostics.py) · [Reference](../../../reference/35_agentic_diagnostics.py)

**34.** `turn_gspo_loss` uses `[B,T]` log-probabilities and supplied `[B,K]` advantages indexed by turn, not necessarily broadcast episode credit. Mask before indexing, skip empty turns and clip symmetrically once per turn. `mt_dapo_loss` uses `[B,G,T]`: exclude `faults` before centering, skip constant groups, discount centered credit by `gamma ** (last_turn - turn)`, clip asymmetrically and average active tokens. Both return differentiable zero when empty; only `new` receives gradients.

**35.** `token_coefficients` returns detached **ascent** coefficients, not loss derivatives. On action positions compare $\hat{A}_ {i}/\sum_j N_j$ with $\hat{A}_ {i}/(n_{i,k}\sum_j T_j)$. Count distinct nonempty turns per row, ignoring gaps. `task_shares` sums absolute coefficients by task then normalizes. Observations, absent tasks and zero-total batches contribute zero. This measures scalar weights before network Jacobians, not parameter gradient norms.

```bash
bash run-test 34
bash run-test 35
```

1. In the opening example, what changes if the tool log doubles but all action scores and rewards stay fixed?
2. Why can equal turn weights still penalize a correct query in a failed episode?

## 6. Further Reading & Navigation

[DAPO](https://arxiv.org/abs/2503.14476) · [GSPO](https://arxiv.org/abs/2507.18071) · [GiGPO](https://arxiv.org/abs/2505.10978) · [ALGORITHMS.md](../../../ALGORITHMS.md)

[Previous · 21](ch21_agentic_coldstart.md) · [Next · 23](ch23_agentic_tree_gigpo.md)
