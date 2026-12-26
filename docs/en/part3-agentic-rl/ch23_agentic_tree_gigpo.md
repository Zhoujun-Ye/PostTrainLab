[简体中文](../../zh/part3-agentic-rl/ch23_agentic_tree_gigpo.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 23 · Step-Level Credit Assignment: Tree-GRPO and GiGPO

## Overview & Core Question

An agent locates a defect, makes the right edit, then overwrites it. Its last test fails. Episode Credit gives all three actions the same verdict relative to other attempts. **What could we compare the edit against, holding the investigation fixed?** A different run that never found the file is a poor control.

Step-Level Credit Assignment needs comparable decisions. Tree-GRPO creates shared histories during sampling. GiGPO (Group-in-Group Policy Optimization) searches independent runs for comparable visits after sampling. Neither requires a learned critic. Keep two questions separate: **where did the samples come from**, and **which quantity gets scored**?

## Intuition & Visual Walkthrough

Freeze the workspace just after reproducing a bug. From that snapshot try three actions, then finish each in two ways. A leaf records a verifier result, not a judgment about the first action.

```mermaid
flowchart LR
  X["Prompt x"] --> U["Same failing test: parent value 0.5"]
  U --> A["Fix parser: 1, 1"]
  U --> B["Inspect input: 1, 0"]
  U --> C["Retry unchanged: 0, 0"]
  A --> D["1 - 0.5 = +0.5"]
  B --> E["0.5 - 0.5 = 0"]
  C --> F["0 - 0.5 = -0.5"]
```

The middle action leads to both a win and a loss. Its **local edge** score is zero, yet the two **complete trajectories** can have opposite scores. No comparison here tells us whether reproducing the bug was necessary: every branch already did it.

## Core Mathematics & Algorithm

### Tree-GRPO: two comparisons per leaf (36c)

Let $\mathcal{T}_j$ contain the completed trajectories of tree $j$ and $\mathcal{P}$ all completed trajectories for the same prompt. Count each sampled leaf once, even when rewards repeat. For a trajectory $H$ define the population mean and standard deviation of rewards in group $S$ as $\mu_S,\sigma_S$. Equations 6–7 give

$$
Z_S(H)=\frac{R(H)-\mu_S}{\sigma_S+\delta},
\qquad \hat{A}(H)=Z_{\mathcal{T}_ {j}}(H)+Z_{\mathcal{P}}(H),\quad \delta>0.
$$

For trees `[1,1]` and `[0,0,0,0]`, both within-tree terms vanish. The pooled mean is $1/3$, not $1/2$. Ignoring the tiny stabilizer, the winners still get $\sqrt{2}$ and the losers $-1/\sqrt{2}$. Branching changes the sample structure; it does not make this a per-edge formula.

### One split: where the shrinkage comes from (36a)

Write $M_b$ for the valid leaf count below child $v_b$. Average within a child, then weight children by their leaf counts to recover the mean over the entire parent subtree:

$$
Y_b=\hat{V}(v_b)=\frac{1}{M_b}\sum_{\tau\in\mathcal{L}(v_b)}R(\tau),
\quad \hat{V}(u)=\frac{\sum_b M_bY_b}{\sum_b M_b},
\quad C_b=Y_b-\hat{V}(u).
$$

Only for equal sizes does the baseline reduce in general to the simple mean of $B\ge2$ children. Separating the branch being scored gives

$$
C_b=\frac{B-1}{B}Y_b-\frac{1}{B}\sum_{j\ne b}Y_j
=\frac{B-1}{B}\left(Y_b-\frac{\sum_{j\ne b}Y_j}{B-1}\right)
=\frac{B-1}{B}C_b^{\mathrm{LOO}}.
$$

Why does leave-one-out matter? Fix $h=h_u$, sample independent sibling actions and subtrees under $\pi=\pi_{\theta_{\mathrm{old}}}$ and the same environment. Set $g_b=\nabla_\theta\log\pi_\theta(a^{(b)}\mid h)$ at the old parameters. The score has mean zero because differentiating the sum of action probabilities gives $\nabla_\theta 1=0$. Thus for $j\ne b$,

$$
\mathbb{E}[Y_jg_b\mid h]=\mathbb{E}[Y_j\mid h]\mathbb{E}[g_b\mid h]=0,
\qquad \mathbb{E}[Y_b\mid h,a^{(b)}]=Q^\pi(h,a^{(b)}).
$$

Condition first on the sampled action in the surviving term. Subtracting $V^\pi(h)$ there costs nothing by the same zero-mean identity:

$$
\mathbb{E}[C_bg_b\mid h]
=\frac{B-1}{B}\mathbb{E}[(Q^\pi(h,a^{(b)})-V^\pi(h))g_b\mid h].
$$

LOO restores the exact conditional policy gradient. This proof is for **unstandardized local contrasts**, not the two random z-scores in 36c. The benefit of matching prefixes follows by writing $R=(R-V^\pi(h))+V^\pi(h)$. The residual has zero conditional mean, so the cross term vanishes:

$$
\mathrm{Var}(R\mid x)=
\mathbb{E}[\mathrm{Var}(R\mid h)\mid x]
+\mathrm{Var}(V^\pi(h)\mid x).
$$

Comparing siblings cancels the common starting value, removing the second source of variation. Later actions and tool randomness still contribute to the first.

### GiGPO: reuse visits, not snapshots (36b)

For one task, compute Episode Credit $\hat{A}_ {i}^{\mathrm{ep}}$ across rollouts. Then work backwards through rewards and group **visits**, even at different turn indices, by an Anchor State $s=\phi(h_{i,k})$:

$$
G_{i,k}=\sum_{m=k}^{T_i}\gamma^{m-k}r_{i,m},
\qquad \mathcal{G}(s)=\lbrace(j,l):\phi(h_{j,l})=s\rbrace.
$$

$$
\hat{A}_ {i,k}^{\mathrm{step}}=\frac{G_{i,k}-\bar{G}_ {\mathcal{G}(s)}}{\sigma_{\mathcal{G}(s)}+\delta},
\qquad \hat{A}_ {i,k}=\hat{A}_ {i}^{\mathrm{ep}}+\omega\hat{A}_{i,k}^{\mathrm{step}}.
$$

A singleton or constant group adds zero. For visits with returns 0 and 1, the local terms are approximately $-1,+1$. A failed episode with credit $-0.6$ but a locally strong turn gets $-0.6+0.8=0.2$ at $\omega=0.8$. Broadcast only to that turn's action tokens for the clipped update. Setting $\omega=0$ restores episode-only GRPO.

**Does a repeated screen mean the same decision?** With enough representative visits, iterated expectation gives the limiting baseline $b_s=\mathbb{E}[G\mid s]=\mathbb{E}[V^\pi(H)\mid\phi(H)=s]$. Add and subtract the specific history value before standardizing:

$$
\mathbb{E}[G-b_s\mid h,a]=Q^\pi(h,a)-b_s
=A^\pi(h,a)+\underbrace{V^\pi(h)-b_s}_{\text{anchor mismatch}}.
$$

The last term vanishes for every history precisely when the anchor preserves the conditional mean return. Suppose two equally frequent histories look identical but have five turns versus one left, with values 0.8 and 0.2. The common baseline 0.5 gives even an average action in the first history a spurious +0.3. More samples estimate that wrong comparison more precisely.

## Pitfalls & Practical Insights

> [!WARNING]
> A snapshot must include hidden edits, tool state and remaining budget. A hash of the last observation alone can merge incompatible states. Conversely, hashing every timestamp may leave only singletons.

> [!TIP]
> Track the fraction of valid turns with nonconstant peers alongside the collision audit. A high revisit rate alone says nothing about usable contrast.

## Hands-On Exercises & Self-Check

[36_agentic_credit.py](../../../exercises/36_agentic_credit.py) · [Tests](../../../tests/test_36_agentic_credit.py) · [Worked solution](../../../reference/36_agentic_credit.py)

- 36a `tree_branch_advantages`: `[K,S]` to `[K]`. For `[1]` versus `[0,0,0]`, expect `[0.75,-0.25]`. The leaf-weighted sum, not the ordinary sum, is zero.
- 36b `gigpo_advantages`: `returns` is already discounted. Group valid `[B,G,T]` entries within each task, then broadcast `[B,G]` episode advantages. Never let padding inherit them.
- 36c `tree_grpo_advantages`: retain `[B,M,S]`, ignore empty trees. Both 36b and 36c use population std plus `std_eps` and zero padding. Detach all three outputs.

```bash
bash run-test 36
```

1. With two equal branches, why is the inclusive gradient half the LOO gradient?
2. Which term could still reward a uniformly successful tree, and why can't a local split do so?

## Further Reading & Navigation

[Tree-GRPO 

[Algorithm guide](../../../ALGORITHMS.md) · [Previous (22)](ch22_agentic_mt_grpo.md) · [Next (24)](ch24_agentic_vapo_vineppo.md)
