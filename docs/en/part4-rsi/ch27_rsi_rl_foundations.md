[简体中文](../../zh/part4-rsi/ch27_rsi_rl_foundations.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 27 · RSI as Outer-Loop Policy Iteration

## 1. Overview & Core Question

A coding model goes from 40% to 46% on independent tests. Its training data included tests it wrote itself. Did writing tests help? The missing number is what the **same 40% model** would have achieved by spending that entire budget on the original training recipe.

Recursive Self-Improvement (RSI) asks a second question after “Did the policy improve?”: **Did the policy change how its successor learns, making subsequent compute more productive?** This is Outer-Loop Policy Iteration. The object being redesigned is the training process itself.

## 2. Intuition & Visual Walkthrough

```mermaid
flowchart TD
    P["Current policy"] --> U["Propose traces, tasks or stack edits"]
    U --> V["External checks: tests, kernel or sandbox"]
    V --> D["Verified targets or validated changes"]
    D --> T["Train on upgraded stack"]
    P --> T
    P --> F["Control: train on frozen stack"]
    T --> E["Independent evaluation at equal inference cost"]
    F --> E
    E -->|Promoted policy| P
```

Fork the checkpoint. Give each branch 100 compute units. The upgraded branch spends 30 on proposing and checking tests and 70 on learning; the control can spend all 100 on the original recipe. Suppose the control reaches 48%.

| Comparison | Hold fixed | Observation | What it establishes |
|---|---|---|---|
| Search | Weights, tasks, grader | One try 40%, verified search 70% | Extra inference finds solutions; log cost per extra solve |
| Transfer | Inference budget and harness | One try 40% to 46% | The updated weights retained a gain without search |
| Recursion | Start, total training cost, promotion rule | Upgraded 46% vs frozen 48% | The upgrade lost 2 points at equal cost |

The first two comparisons can both be positive while the third is negative. And a gap between search and one try is not a pool of points guaranteed to transfer.

## 3. Core Mathematics & Algorithm

### What changes between generations?

Write the training stack as tasks and trajectories, environment and harness, verifier or search rule, and learner, respectively:

$$
\mathcal{S}^{(k)}=(\mathcal{D}^{(k)},\mathcal{E}^{(k)},R^{(k)},\mathcal{A}^{(k)}).
$$

The inner loop computes $\mathrm{RL}(\pi^{(k)};\mathcal{S}^{(k)})$ with the recipe fixed. In the outer loop, first let the policy upgrade that recipe, then train:

$$
\mathcal{S}^{(k+1)}=\mathcal{U}(\pi^{(k)},\mathcal{S}^{(k)}),\qquad
\pi^{(k+1)}=\mathcal{F}(\pi^{(k)})=\mathrm{RL}(\pi^{(k)};\mathcal{S}^{(k+1)}).
$$

The shorthand $\mathcal{F}$ hides stack history. Two copies of the same weights may learn differently from different archives. Freezing the stack freezes the **rules**, not necessarily the realized random rollouts.

### Derive the counterfactual

Let $J_k=J(\pi^{(k)})$ use one independent suite and fixed inference budget $B_{\mathrm{eval}}$. Charge proposals, rejected trials, verification, search and updates to $C_k>0$. Insert and cancel intermediate scores:

$$
J_K-J_0=\sum_{k=0}^{K-1}(J_{k+1}-J_k)
=\sum_{k=0}^{K-1} C_k\eta_k,\qquad
\eta_k=\frac{J_{k+1}-J_k}{C_k}.
$$

More total gain can simply mean more compute. For the same start and budget define $f_k(S)=J(\mathrm{RL}(\pi^{(k)};S))$. Subtract the two productivities; the starting score cancels:

$$
\eta_k(S)=\frac{f_k(S)-J_k}{C_k},\qquad
\Delta_{\mathrm{rec}}^{(k)}
=\eta_k(\mathcal{S}^{(k+1)})-\eta_k(\mathcal{S}^{(0)})
=\frac{f_k(\mathcal{S}^{(k+1)})-f_k(\mathcal{S}^{(0)})}{C_k}.
$$

In the example this is $(6-8)/100=-0.02$ percentage points per unit. With an unchanged stack the population contrast is zero. With a useful upgrade, both learning curves might flatten as tasks saturate; the relevant test is a **sustained positive difference**, not whether each new slope exceeds the previous slope.

### Locate the bottleneck in the gradient

$$
\hat{g}^{(k)}=\frac{1}{G}\sum_{i=1}^G\sum_{t=1}^{T_i}
\nabla_\theta\log\pi_\theta(a_{i,t}\mid s_{i,t})\thinspace\hat{A}_{i,t}.
$$

1. **Which trajectories enter the sum?** For a binary verifier, write $p=p_k(x)$ for single-try success. Since $R^2=R$, variance is $p-p^2$. In $G$ independent draws the probability of a mixed group is $1-(1-p)^G-p^G$. Even at $p=0.01$, eight draws miss every success about 92.3% of the time. Search can improve trajectories on fixed tasks; self-play can instead propose distinct, valid tasks near the solver's frontier.
2. **Can the policy see and trust the distinction?** A harness that hides a failed assertion aliases different states. A reward $R=R^{\star}+\delta$ may favor the wrong action even with perfect observations. Replay failures with richer observations or independent grading before increasing sample count.
3. **Where does credit land?** A final score repeated over 100 decisions may bury the one useful edit. Inspect step baselines, advantage variance and sign-specific clipping. Test a proposed estimator, schedule or kernel in isolation before attributing gains to the agent that proposed it.

## 4. Pitfalls & Practical Insights

> [!WARNING]
> A uniform group kills the centered outcome term $R_i-\bar{R}$, not every gradient. An uncentered return can still produce sample noise; a teacher can distinguish two failures.

> [!TIP]
> Run paired forks at each checkpoint for the local contrast and a frozen-recipe run from generation zero for the cumulative effect. After the branches diverge, subtracting their final scores no longer isolates a single round. Repeat across seeds.

> [!NOTE]
> One faster kernel establishes an artifact gain. To test research ability, give both proposers the same starting code, logs and search budget and compare independently validated improvements per unit cost.

## 5. Hands-On Exercises & Self-Check

Revisit exercise 38 · [38_search_distill.py](../../../exercises/38_search_distill.py) · [Tests](../../../tests/test_38_search_distill.py) · [Worked answer](../../../reference/38_search_distill.py)

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 38
POSTTRAINLAB_TARGET=reference bash run-test 38
```

Read `search_distill_round` as a measurement instrument. `coverage` counts training prompts with any accepted candidate. `before` and `after` are exact Held-Out Pass@1 under `truth` without search. `verified_loss` supplies the imitation update. The argument `k` counts attempts, **not generations**. No field records a frozen-stack branch or total compute.

1. Could doubling `k` increase coverage with no change to the starting weights? Which comparison would test transfer?
2. If productivity falls from 0.06 to 0.04 while the matched frozen control falls from 0.05 to 0.01, what happened to the recursive gap?

## 6. Further Reading & Navigation

[Expert Iteration](https://arxiv.org/abs/1705.08439) · [STaR](https://arxiv.org/abs/2203.14465) · [DeepSeekMath](https://arxiv.org/abs/2402.03300)

[ALGORITHMS.md](../../../ALGORITHMS.md)

[Previous: 26](../part3-agentic-rl/ch26_agentic_context_scaling.md) · [Next: 28](ch28_rsi_search_distill_evolution.md)
