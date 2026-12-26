[简体中文](../../zh/part3-agentic-rl/ch20_agentic_selfplay_worldmodels.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 20 · Self-Play, World Models, and the Era of Experience

## 1. Overview & Core Question

A coding agent passes every exercise in its pool. Repeating the suite produces plenty of tokens and no within-task contrast. Meanwhile each new build takes minutes. These are different bottlenecks: **Self-Play changes which tasks we try; a World Model changes where we try them.** Neither gets to redefine success.

## 2. Intuition & Visual Walkthrough

```mermaid
flowchart TD
 P["Proposer: task and verifier"] --> C["Sandbox: valid and repeatable?"]
 C --> I["Invalid: zero proposer reward"]
 C --> S["Valid: G independent attempts"]
 S --> R["Real outcomes"] --> D["Difficulty reward"] --> P
 R --> U["Solver update"] --> S
 S --> L["Real transition log"] --> M["World model"] --> B["Short simulated branches"] --> U
```

Imagine proposing a parser repair. Four clean attempts get `[1,0,1,0]`. The solver gets four separate grades; the proposer gets a single high grade for finding a boundary of competence. Once the solver handles the edge case every time, the very same task stops paying the proposer.

For the lower loop, branch from a real failing build and predict the next test output for several edits. If the simulator always prints `PASS` for an unfamiliar option, the apparent shortcut must be checked in a real build before trusting it.

## 3. Core Mathematics & Algorithm

### A curriculum, not a zero-sum game

The asymmetric roles may share parameters but use different prompts and rewards. Let $p(x)=\mathbb{E}_ {\pi_{\mathrm{solv}},\mathcal{E}}[R\mid x]$ for binary $R$. Holding the other role fixed, each maximizes its own objective:

$$
J_{\mathrm{solv}}=\mathbb{E}_ {x\sim\pi_{\mathrm{prop}}}[p(x)],
\qquad J_{\mathrm{prop}}=\mathbb{E}_ {x\sim\pi_{\mathrm{prop}}}[R_{\mathrm{prop}}(x)].
$$

Paying $1-p$ invites impossible tasks. Instead, reject invalid, trivial or unstable tasks with zero reward. For a valid task use rescaled empirical variance:

$$
\hat{p}=\frac{1}{G}\sum_{i=1}^G R_i,\quad
R_{\mathrm{prop}}=4\hat{p}(1-\hat{p})=1-(2\hat{p}-1)^2.
$$

With four attempts, zero through four passes pay 0, 0.75, 1, 0.75, 0. But the reward **at the mean** is not the **mean reward**. For independent trials at fixed $x$, $G\hat{p}$ is binomial, so

$$
\mathbb{E}[\hat{p}]=p,\quad
\mathbb{E}[\hat{p}^2]=p^2+\mathrm{Var}(\hat{p})=p^2+\frac{p(1-p)}{G}.
$$

$$
\mathbb{E}[R_{\mathrm{prop}}\mid x]
=4(p-\mathbb{E}[\hat{p}^2])=4\frac{G-1}{G}p(1-p).
$$

At $p=1/2,G=4$ expect 0.75, not 1. With one attempt all tasks tie at zero. After validation and scoring, update both sets of rollouts with their respective rewards, for example using DAPO or GSPO, then propose again against the new solver.

### How far can we simulate?

Fit $\hat{P}_ {\psi}(o\mid h,a)$ on real transitions. A Dyna-style loop mixes simulated experience with actual execution and refreshes the model as the policy changes. To see why, compare the **same** policy in reality and simulation, with trajectory laws $P,Q$ and the same terminal reward in $[0,R_{\max}]$.

Since the signed mass sums to zero, subtracting half the reward range changes nothing. The centered reward has magnitude at most half the range, giving total variation (TV):

$$
|J_P-J_Q|=\left|\sum_\tau(P(\tau)-Q(\tau))(R(\tau)-R_{\max}/2)\right|
\le R_{\max} D_{\mathrm{TV}}(P,Q),
$$

$$
D_{\mathrm{TV}}(P,Q)=\frac{1}{2}\sum_\tau|P(\tau)-Q(\tau)|.
$$

Replace one simulated turn at a time. $P^{(m)}$ uses the real kernel for the first $m$ turns and the simulated kernel thereafter. The policy acts throughout.

```text
P^(0)   sim    sim    sim
P^(1)   real   sim    sim
P^(2)   real   real   sim
P^(3)   real   real   real
```

Telescope $P-Q=\sum_{m=1}^T(P^{(m)}-P^{(m-1)})$ and apply the triangle inequality. Adjacent rows share the real prefix through action $a_m$. For each possible reply they also share a conditional simulated suffix whose probabilities sum to one. Summing out that suffix leaves exactly one local discrepancy:

$$
D_{\mathrm{TV}}(P^{(m)},P^{(m-1)})=
\mathbb{E}_ {(h_m,a_m)\sim P}
[D_{\mathrm{TV}}(P_{\mathcal{E}}(\cdot\mid h_m,a_m),\hat{P}_\psi(\cdot\mid h_m,a_m))]
=\delta_m.
$$

$$
|J_P-J_Q|\le R_{\max}\sum_{m=1}^T\delta_m
\le R_{\max}T\max_m\delta_m.
$$

For unit terminal reward and per-turn error at most 0.02 on real visits, five turns give an upper bound of 0.10, not a prediction of 10% loss. With bounded rewards every turn, apply the bound to each prefix: $\sum_{k=1}^T k=T(T+1)/2$ explains the quadratic worst-case scaling.

## 4. Pitfalls & Practical Insights

> [!WARNING]
> A coin-flip verifier has the ideal pass rate and no skill signal. Repeat identical submissions before interpreting a mixed group as evidence of learnability. The variance reward is a curriculum proxy, not a proof of progress.

> [!TIP]
> The expectation in $\delta_m$ uses the current policy's real visits, not an old validation log. Keep branches short, execute novel actions for real under sandbox constraints, and refresh the model. Otherwise the solver may learn where the simulator is wrong.

## 5. Hands-On Exercises & Self-Check

Reading only. Trace two neighboring rows of the hybrid diagram and mark the first reply that can differ. No coding exercise or test command is assigned.

1. With $p=1/2$, why does increasing $G$ from 2 to 8 raise the expected proposer reward without changing the task?
2. Why can the simulated suffix be summed out even though two different replies may trigger completely different next actions?

## 6. Further Reading & Navigation

[Absolute Zero](https://arxiv.org/abs/2505.03335) · [R-Zero](https://arxiv.org/abs/2508.05004) · [Model-Based Policy Optimization](https://arxiv.org/abs/1906.08253) · [ALGORITHMS.md](../../../ALGORITHMS.md)

[Previous · 19](ch19_agentic_environments.md) · [Next · 21](ch21_agentic_coldstart.md)
