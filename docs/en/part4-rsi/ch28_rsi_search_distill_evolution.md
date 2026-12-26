[简体中文](../../zh/part4-rsi/ch28_rsi_search_distill_evolution.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 28 · Search, Distillation, and Self-Evolution

## 1. Overview & Core Question

A slow solver can afford eight attempts. Its deployed successor gets one. **What distribution should the successor imitate, and how much of the search advantage can it lose?** Expert Iteration separates constructing a better decision rule from fitting it into a model. The same distinction matters when the output is a program, a curriculum or a change to the training code.

## 2. Intuition & Visual Walkthrough

```mermaid
flowchart TD
    A["Self-play: propose and validate frontier tasks"] --> B["Search: sample N attempts per task"]
    B --> C["Verify: retain passing trajectories"]
    C --> D["Distill: fit a new policy"]
    D --> E["Gate: compare one attempt on independent validation"]
    E -->|Next generation| A
    C --> F["Log unsolved prompts and regressions"]
```

Suppose three answers A, B, C have probabilities $(0.6,0.3,0.1)$ and only B and C pass. One draw succeeds with probability 0.4. Four independent draws find at least one success with probability $1-0.6^4=0.8704$. But the **first passing answer**, conditional on success, is B 75% of the time and C 25%, not 50:50.

| Quantity | In this example | Denominator |
|---|---|---|
| Base success | 0.4 | All single draws |
| Expected coverage | 0.8704 | All groups of four |
| Verified target reward | 1 | Accepted draws only |
| Student success | Unknown | Fresh single draws after fitting |

## 3. Core Mathematics & Algorithm

### 1. Search-Verify-Distill: construct the teacher

Fix $x$, abbreviate the old policy by $\pi$, let $R$ be binary and $p=\sum_y\pi(y)R(y)>0$. For a passing $y$, sum over the position of the first success:

$$
\mathbb{P}(\text{first pass is }y)=\pi(y)\sum_{j=0}^{N-1}(1-p)^j
=\pi(y)\frac{1-(1-p)^N}{p}.
$$

Divide by the probability of any success. The cap disappears from the conditional law, **not** from which prompts reach training:

$$
T_{\mathrm{RS}}(y\mid x)=\frac{\pi(y\mid x)\mathbf{1}[R(x,y)=1]}{p(x)},\qquad
\mu_{\mathrm{solved}}(x)\propto\mu(x)[1-(1-p(x))^N].
$$

With no support ($p=0$) there is no target. For analysis only, leave those prompts unchanged. Since $R^2=R$, the ideal conditional reward is $p/p=1$ elsewhere. Thus the ideal search gain is $\mathbb{E}_\mu[(1-p)\mathbf{1}[p>0]]$. Tiny positive $p$ gives a huge ideal gap but almost no finite-budget data.

For graded rewards, a soft alternative is the Gibbs tilt. Here $\beta$ is **inverse temperature**:

$$
T_\beta(y)=\frac{\pi(y)e^{\beta R(y)}}{Z(\beta)},\qquad
Z(\beta)=\sum_y\pi(y)e^{\beta R(y)}.
$$

At zero we recover $\pi$. For binary rewards the passing mass is $pe^\beta/(1-p+pe^\beta)$, so the large-$\beta$ limit recovers rejection sampling when $p>0$. To see why reward improves, differentiate the normalizer twice:

$$
\mathbb{E}_ {T_\beta}R=\frac{Z'}{Z},\qquad
\frac{d}{d\beta}\frac{Z'}{Z}=\frac{Z''}{Z}-\left(\frac{Z'}{Z}\right)^2
=\mathrm{Var}_ {T_\beta}(R)\ge 0.
$$

An even more useful identity follows by averaging $\log(T_\beta/\pi)=\beta R-\log Z$ under both distributions and subtracting. For $\beta>0$:

$$
\mathbb{E}_ {T_\beta}R-\mathbb{E}_ {\pi} R
=\frac{D_{\mathrm{KL}}(T_\beta \parallel \pi)+D_{\mathrm{KL}}(\pi \parallel T_\beta)}{\beta}
\ge\frac{D_{\mathrm{KL}}(T_\beta \parallel \pi)}{\beta}.
$$

This is about the reward used for search. Best-of-N and tree search also change the target but need not follow this Gibbs law.

### 2. Distillation: account for projection error

Freeze the search teacher $T$. Project onto the policy class $\Pi$ by minimizing over $q\in\Pi$:

$$
\mathbb{E}_ {\mu} D_{\mathrm{KL}}(T \parallel q)
=\mathbb{E}_ {\mu}\sum_y T(y\mid x)\log T(y\mid x)
-\mathbb{E}_{\mu,T}\log q(y\mid x).
$$

The first term is negative teacher entropy, constant in $q$. Hence maximum likelihood on verified samples approximates forward-KL projection (RFT). OPD instead queries a teacher along student prefixes; online RLVR can use fresh failures as well as successes. STaR can rationalize failed attempts given the correct answer; Exercise 38 does not.

How much reward can the fitted student lose? For $0\le R\le1$, subtract $1/2$ because $\sum_y(T-q)=0$. Then use Pinsker's inequality:

$$
\left|\sum_y(R-1/2)(T-q)\right|
\le\frac{1}{2}\sum_y|T-q|
=D_{\mathrm{TV}}(T,q)\le\sqrt{D_{\mathrm{KL}}(T \parallel q)/2}.
$$

Average over the **same** $\mu$ and apply Jensen to the concave square root. Write $\varepsilon=\mathbb{E}_ {\mu} D_{\mathrm{KL}}(T \parallel q)$ and $J(q)=\mathbb{E}_{\mu,q}R$. Add and subtract the teacher score:

$$
J(q)-J(\pi)=\underbrace{J(T)-J(\pi)}_ {\Delta_{\mathrm{search}}}
-[J(T)-J(q)]\ge\Delta_{\mathrm{search}}-\sqrt{\varepsilon/2}.
$$

A gap of 0.12 and residual KL of 0.02 nats guarantee at least 0.02 gain under these assumptions. A negative bound is inconclusive. Training cross-entropy is not residual KL, and neither a different grader nor a new task distribution inherits this guarantee.

### 3. What persists: curriculum, archive or researcher?

In self-play, validate and deduplicate proposed tasks near $0<\hat{p}_k(x)<1$, search them, fit verified targets, then compare with a fixed-pool run. A measured zero in a small pilot is not proof of zero support. Keep old task families in validation.

In an AlphaEvolve-style archive, store triples $(c,s(c),d(c))$: program, measured fitness and niche descriptor. Sample diverse parents $B_t$ from $\mathcal{P}_t$, propose edits from $\pi(\cdot\mid B_t)$, and admit only correct edits $\mathcal{V}_t$. With stable scores and elitism in each niche:

$$
\mathcal{P}_ {t+1}=\mathrm{Select}(\mathcal{P}_ {t}\cup\mathcal{V}_ {t}),\qquad
F_{t+1}^{\star}=\max\left(F_t^{\star},\max_{c\in\mathcal{V}_t}s(c)\right)\ge F_t^{\star}.
$$

An empty valid set keeps the old best. Even frozen weights enjoy this guarantee. Training on successful parent-edit pairs is a separate intervention.

| Claim | Matched-budget test |
|---|---|
| Better archive | Same proposer, initial vs evolved parents |
| Better proposer | Reset both models to the same archive and hidden inputs |
| Better research loop | Compare validated stack improvements per total cost across generations against frozen training |

## 4. Pitfalls & Practical Insights

> [!WARNING]
> Pooling every passing sample weights easy prompts more. Equal solved-prompt weighting removes the extra multiplicity across prompts, not the probability of missing a prompt entirely.

> [!TIP]
> If a kernel takes 10% of runtime, doubling its speed saves only 5% end to end. Retest research edits at full scale, including rollout and I/O, and charge rejected experiments too.

> [!NOTE]
> Independent validation can gate promotion in a full system. The exercise's `heldout` split is for reporting only, never for that gate.

## 5. Hands-On Exercises & Self-Check

Primary exercise 38 · [38_search_distill.py](../../../exercises/38_search_distill.py) · [Tests](../../../tests/test_38_search_distill.py) · [Worked answer](../../../reference/38_search_distill.py)

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 38
POSTTRAINLAB_TARGET=reference bash run-test 38
```

For `verified_loss`, let $a_{ij}$ be the Boolean acceptance mask, $n_i=\sum_j a_{ij}$ and $I=\lbrace i:n_i>0\rbrace$. Gather log probabilities from `[B,V]` using `[B,k]` IDs. Keep duplicates: three passes on one prompt and one on another get weights $1/6,1/6,1/6,1/2$.

$$
L=-\frac{1}{|I|}\sum_{i\in I}\frac{1}{n_i}\sum_j a_{ij}\log q_\theta(y_{ij}\mid x_i).
$$

Only logits receive gradients. For empty $I$ return a differentiable zero. In `search_distill_round`:

1. Reject overlapping or empty splits and `k < 1`. Clear stale gradients. Measure exact Held-Out Pass@1 by summing probability on true answers per held-out row and averaging.
2. Under `no_grad`, draw training answers with `torch.multinomial`, `replacement=True` and the supplied generator. Look up training `verifier` only.
3. If anything passes, recompute training logits with gradients for the fixed samples and step once. Otherwise skip the step and report scalar zero loss. Return detached `candidates`, `accepted`, `loss`, `coverage`, `before`, `after`.

**Self-check**

1. Why does raising the cap change the mix of prompts but not B's conditional 75% share?
2. If the archive improves but the new proposer ties the old one from identical parents, which gain is still unproven?

## 6. Further Reading & Navigation

[Expert Iteration](https://arxiv.org/abs/1705.08439) · [RFT](https://arxiv.org/abs/2308.01825) · [STaR](https://arxiv.org/abs/2203.14465) · [AlphaEvolve](https://deepmind.google/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/)

[ALGORITHMS.md](../../../ALGORITHMS.md)

[Previous: 27](ch27_rsi_rl_foundations.md) · [Next: 29](ch29_rsi_grounding_limits.md)
