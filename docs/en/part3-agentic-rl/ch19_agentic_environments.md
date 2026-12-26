[简体中文](../../zh/part3-agentic-rl/ch19_agentic_environments.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 19 · Interactive Environments and Verifiable Tasks

## 1. Overview & Core Question

Two agents receive the same issue. The first writes a patch but runs out of time. The second starts in the same directory, runs the tests and passes without editing anything. **What did the reward measure?** Without a clean reset, even a perfectly accurate test can credit the wrong policy behavior.

A Verifiable Environment must make actions consequential, evidence useful and outcomes comparable. Scaling the number of prompts before checking those properties scales the errors too.

## 2. Intuition & Visual Walkthrough

```mermaid
flowchart TD
 S["Frozen snapshot"] --> W["Fresh writable Sandbox"]
 W --> A["Agent action"] --> E["Execute in workspace"]
 E --> O["Exit code and diagnostics"] --> A
 E --> F["Final state and trace"] --> V["Isolated verifier"]
 H["Hidden tests and references"] --> V --> R["Pass or fail"]
```

Follow the arrows backwards from the score. A submission can change the files being judged but cannot rewrite the criteria. A useful failure says `column user_id missing`, not simply `failed`. It narrows the next query without disclosing hidden answers.

Domain | Evidence gathering | Independent check | Behavior reinforced
---|---|---|---
Coding | Search files, edit, run tests | Hidden integration tests | Test a debugging hypothesis
Research | Search, fetch, compute | Exact answer or rubric with citations | Cross-check several hops
OS and tools | GUI, API, SQL | Database, DOM or file diff | Recover without side effects

## 3. Core Mathematics & Algorithm

### Five contracts

$$
\mathcal{I}=(x,s_0^{\mathrm{env}},\mathcal{T}_ {\mathcal{E}},
\mathcal{O}_{\mathcal{E}},V),\qquad V(s_T^{\mathrm{env}},\tau)\in\lbrace0,1\rbrace.
$$

The instruction and snapshot fix the starting problem. The transition kernel describes what changes; the observation kernel describes what is revealed. They need not coincide: a database write can succeed even if the reply times out.

1. Grade the actual outcome, not a claim of completion.
2. Split $s=(s^{\mathrm{work}},s^{\mathrm{ver}})$. Isolate grading data from reads and enforce the write invariant below for every allowed action.
3. Reset cheaply to the same snapshot for all $G$ attempts. Control or log external randomness separately.
4. Return enough diagnostics to distinguish recoverable errors.
5. Give tools information absent from the prompt that can change the best action. A query that just echoes the prompt teaches little about when to investigate.

$$
\mathcal{T}_{\mathcal{E}}((s')^{\mathrm{ver}}=s^{\mathrm{ver}}\mid s,a)=1
\qquad \forall a\in\mathcal{A}.
$$

### What noisy grading does to the gradient

Assume error rates depend only on true binary success $R^{\star}$: a false negative with probability $\alpha$, a false positive with probability $\beta$. Conditioning on the trajectory gives two cases in one line:

$$
q=\mathbb{E}[\tilde{R}\mid\tau]=(1-\alpha)R^{\star}+\beta(1-R^{\star})
=(1-\alpha-\beta)R^{\star}+\beta.
$$

For $S=\nabla_\theta\log P_\theta(\tau\mid x)$, the score has mean zero because $\sum_\tau\nabla_\theta P_\theta(\tau\mid x)=\nabla_\theta 1$. Average over grader randomness first:

$$
\mathbb{E}[\tilde{R} S]=\mathbb{E}[qS]
=(1-\alpha-\beta)\nabla_\theta J^{\star}+\beta\mathbb{E}[S]
=(1-\alpha-\beta)\nabla_\theta J^{\star}.
$$

$$
\mathrm{Var}(\tilde{R}\mid\tau)=q(1-q)
=\alpha(1-\alpha)R^{\star}+\beta(1-\beta)(1-R^{\star}).
$$

At $\alpha=0.2,\beta=0.1$, a true pass-rate improvement from 0.4 to 0.6 appears as 0.38 to 0.52. The gap shrinks to 70% while individual grades still fluctuate. At $\alpha+\beta=1$ the signal disappears; above one the direction reverses.

### Admit tasks by execution

For a historical patch run both suites on both snapshots. The new tests must expose the bug (`FAIL_TO_PASS`); existing regressions must stay green (`PASS_TO_PASS`). A test already green before the fix cannot demonstrate the repair.

$$
(V_{\mathrm{new}}(s_{\mathrm{pre}}),V_{\mathrm{new}}(s_{\mathrm{post}}))=(0,1),
\quad (V_{\mathrm{reg}}(s_{\mathrm{pre}}),V_{\mathrm{reg}}(s_{\mathrm{post}}))=(1,1).
$$

For reverse synthesis, start with a unique research answer and remove each evidence hop in turn to test for shortcuts. Or introduce a semantic bug into passing code and write the issue from its trace. For open tasks check both required changes and untouched regions; for prose tie each rubric item to evidence.

## 4. Pitfalls & Practical Insights

> [!WARNING]
> If long solutions time out more often, the error rate depends on the trajectory. The offset can no longer be treated as a constant and the gradient may favor short solutions for the wrong reason. The derivation concerns raw reward gradients, not arbitrary normalized advantages.

> [!TIP]
> Regrade a fixed submission repeatedly, then replay the same actions from fresh snapshots. The first check isolates grader instability; the second also exercises reset and tool behavior.

## 5. Hands-On Exercises & Self-Check

[32_agentic_step.py](../../../exercises/32_agentic_step.py) · [Tests](../../../tests/test_32_agentic_step.py) · [Reference](../../../reference/32_agentic_step.py)

`agentic_step` is a standalone CPU REINFORCE update, not a group algorithm. Reject invalid budgets with `ValueError`. Reset once and collect without gradients. Feed the full `[1,L]` history; sample from the last logits with `torch.multinomial(probs, 1, generator=generator)`. Action 0 is ordinary. Append even the last observation; stop on termination, truncation or budget.

For $K$ actions use zero tail value even at truncation. Teacher-force once with gradients: in `[o0,a1,o1,a2,o2]`, logits at 0 and 2 predict targets at 1 and 3. Use float32 for probabilities, scores and loss.

$$
G_{K+1}=0,\quad G_k=r_k+\gamma G_{k+1},\qquad
L=-\sum_{k=1}^K G_k\log\pi_\theta(a_k\mid h_k).
$$

Clear gradients before backward, step once and return detached history `[1,2K+1]`, returns `[K]` and scalar pre-step loss. Do not import other exercises.

```bash
bash run-test 32
```

1. Why is a read-only hidden test file still a potential leak?
2. Can a grader produce mixed groups when the expected gradient is zero? Give error rates.

## 6. Further Reading & Navigation

[ReAct](https://arxiv.org/abs/2210.03629) · [REINFORCE](https://people.cs.umass.edu/~barto/courses/cs687/williams92simple.pdf) · [ALGORITHMS.md](../../../ALGORITHMS.md)

[Previous · 18](ch18_agentic_pomdp.md) · [Next · 20](ch20_agentic_selfplay_worldmodels.md)
