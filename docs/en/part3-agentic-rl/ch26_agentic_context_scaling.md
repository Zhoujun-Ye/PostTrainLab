[简体中文](../../zh/part3-agentic-rl/ch26_agentic_context_scaling.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 26 · Context Management and Test-Time Scaling

## Overview & Core Question

An agent has enough budget for 24 tool calls. It can spend them following one lead or exploring several. But a call that dumps 8,000 lines may make every later decision harder. **Which evidence should survive, and when is a fresh attempt worth more than another turn?** Neither question requires changing the policy gradient estimator.

Context Management allocates space inside a trajectory. Test-Time Scaling allocates compute across trajectories. They interact: clearing irrelevant output may let a single attempt reach verification at a smaller depth, changing the best number of attempts.

## Intuition & Visual Walkthrough

Early in a repair the user says “keep the public API unchanged.” Ten turns later, a long traceback dominates the window. Dropping the oldest messages keeps the latest error but loses the constraint. A patch can now look correct for the wrong task.

```mermaid
flowchart TD
  H["History: constraint, edits, long trace"] --> F["Harness: first failure and full log pointer"]
  F --> C["Compaction: preserve the decision state"]
  H --> W["Isolated worker: find API callers"]
  W --> C
  C --> P["Parent: edit internals, then verify"]
```

A useful handoff might read: “Signature fixed. Empty input fails at parser line 42. Caller expects a list. Guard added, not yet tested. Full trace in log 7. Three calls left.” Compare “parser investigated.” Only the first lets the next turn choose between inspecting, editing and verifying.

**Context rot** can start before the hard limit. The harness can return a minimal diff, cap verbose outputs and retain retrieval pointers. The policy can ask for a line range or a focused test instead of a directory dump. A useful decision rule: reason internally if the needed facts are present; call a tool when an unknown fact could change the next action.

## Core Mathematics & Algorithm

### Memory Folding: preserve beliefs, not wording

A learned Compaction action such as `<fold_memory>` maps $h_k$ to $\tilde{h}_k=\mathcal{C}(h_k)$ with $\tilde{L}_k\ll L_k$. For dense full-sequence attention the quadratic term changes from $O(L_k^2)$ to $O(\tilde{L}_k^2)$. Compressing 16,000 tokens to 4,000 leaves $1/16$ of the pairwise attention work, not necessarily $1/16$ of end-to-end latency.

In a partially observable task, history matters through what it tells us about hidden state. Write $b_h(s)=P_{\mathcal{E}}(s_k^{\mathrm{env}}=s\mid h)$ for the belief over task-relevant states, including constraints and remaining budget. A useful sufficiency criterion is

$$
D_{\mathrm{KL}}(b_{h_k} \parallel b_{\tilde{h}_ {k}})
=\sum_s b_{h_k}(s)\log\frac{b_{h_k}(s)}{b_{\tilde{h}_k}(s)}
\approx0
\quad\Longrightarrow\quad
V^{\star}(h_k)\approx V^{\star}(\tilde{h}_k).
$$

Why? For a fixed future plan, its expected value is the belief-weighted average of its returns from each possible state. Identical beliefs give identical scores for every plan, hence the same maximum. With bounded returns and the same available plans, close beliefs yield close values. A fluent summary that turns “not yet tested” into “passed” can radically change the belief even if only one word changed.

Delegation moves a bounded search into a worker's private trajectory. The parent receives a short answer with evidence rather than every intermediate observation. The same sufficiency test applies: “three callers” may omit the one caller that depends on the old signature. Charge worker calls to the total budget even when they cost no parent context.

### Depth or breadth: start from failure

Choose one cost unit, such as calls or tokens. Allocate $B_{\mathrm{tot}}=KD$ across $K$ independent attempts of depth $D$. Let $p(D)<1$ be the single-attempt success probability. With an exact verifier, only simultaneous failure defeats the whole batch:

$$
P_{\mathrm{pass}}(K,D)=1-(1-p(D))^K.
$$

Multiplication hides the cost of each attempt. Taking logs makes the contributions additive, then substituting $K=B_{\mathrm{tot}}/D$ exposes the gain per unit compute:

$$
\log(1-P_{\mathrm{pass}})=K\log(1-p(D))
=B_{\mathrm{tot}}\frac{\log(1-p(D))}{D}.
$$

$$
h(D)=\frac{-\log(1-p(D))}{D},\qquad
P_{\mathrm{pass}}=1-\exp(-B_{\mathrm{tot}}h(D)).
$$

Maximize $h(D)$, the reduction in log failure probability per unit cost. Only for rare successes does $-\log(1-p)=p+O(p^2)$ justify ranking by $p(D)/D$. The exact criterion compares a deeper run to **all** the shorter runs it displaces.

### Where does another turn stop paying off?

In a smooth relaxation, the derivative of the numerator is $p'(D)/(1-p(D))$. The quotient rule gives

$$
h'(D)=\frac{D\thinspace p'(D)/(1-p(D))+\log(1-p(D))}{D^2}.
$$

At an interior optimum the marginal reduction in log failure equals its average per unit cost:

$$
\frac{D^{\star}p'(D^{\star})}{1-p(D^{\star})}=-\log(1-p(D^{\star})).
$$

- **Depth-limited**, $h'(D)>0$: an extra turn may finally allow the agent to test a patch. Restarting before this threshold just repeats setup.
- **Breadth-limited**, $h'(D)<0$: once the agent keeps revisiting the same lead, fresh attempts can buy more alternatives and may run in parallel.

These signs are local. Compare endpoints and feasible integer allocations too. For 24 calls, suppose pilot runs give the following illustrative rates:

| $D$ | $K$ | $p(D)$ | $h(D)$ | pass@$K$ |
|---:|---:|---:|---:|---:|
| 3 | 8 | 0.02 | 0.0067 | 14.9% |
| 6 | 4 | 0.30 | 0.0594 | 76.0% |
| 12 | 2 | 0.45 | 0.0498 | 69.8% |
| 24 | 1 | 0.55 | 0.0333 | 55.0% |

Four six-call attempts win among these options: $1-0.7^4=0.7599$. One 12-call attempt would need to beat $1-0.7^2=0.51$ to displace two six-call attempts. A higher single-run success rate of 0.45 is not enough.

### Finding a solution versus submitting it

Without an exact verifier, let $\eta(K)$ be the probability of selecting a correct answer **given that one exists**. By conditional probability,

$$
P_{\mathrm{submit}}=\eta(K)P_{\mathrm{pass}}(K,D).
$$

Suppose $\eta(4)=0.75$ and $\eta(2)=0.95$. Four attempts now deliver only $0.75(0.7599)\approx57.0$%, while two deliver $0.95(0.6975)\approx66.3$%. The best choice flips without changing a single rollout. Improving selection can be worth more than sampling again.

## Pitfalls & Practical Insights

> [!WARNING]
> Shared faulty summaries or identical seeds can correlate failures. With perfectly correlated outcomes, $K$ copies succeed only with probability $p(D)$. Estimate joint failure on the same task rather than assuming diversity.

> [!TIP]
> Measure $p(D)$ again after changing compression or tool filters. Include summarization, worker and reranking costs before dividing the remaining budget. Compare total compute and elapsed time separately.

## Hands-On Exercises & Self-Check

**Reading only.** No implementation or test command is assigned. For a paper audit, cover the original trace and use only the handoff above. List the next test, the constraint it must respect and the evidence still missing. Then uncover the trace and check whether your next action changes.

1. Why might a shorter summary with an exact log pointer preserve more value than a long summary that omits verification status?
2. If $\eta(2)=0.95$, how accurate must the four-way selector be to tie two attempts in the table? Use the unrounded pass probabilities.

## Further Reading & Navigation

Compare [anchor sufficiency](ch23_agentic_tree_gigpo.md) with memory sufficiency: one compresses history to compare past actions, the other to choose future ones. [Branch values](ch24_agentic_vapo_vineppo.md) average continuations to estimate a probability; pass@$K$ asks whether any continuation succeeds.

[Algorithm guide](../../../ALGORITHMS.md) · [Previous (25)](ch25_agentic_replay_hybrid.md) · [Next (27)](../part4-rsi/ch27_rsi_rl_foundations.md)
