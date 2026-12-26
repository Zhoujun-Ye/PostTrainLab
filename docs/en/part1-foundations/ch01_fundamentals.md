[简体中文](../../zh/part1-foundations/ch01_fundamentals.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 01 · Reinforcement Learning Fundamentals

## Overview & Core Question

A program passes every test. Which token deserves credit: the loop bound, the variable name, or the final newline? A verifier tells us **how the whole answer did**, not which token to write instead. This is the credit assignment problem.

Pre-training fits next tokens in a broad corpus. Supervised fine-tuning (SFT) uses curated demonstrations and trains on their prefixes. In on-policy reinforcement learning (RL), the model visits prefixes of its own choosing. Even a solution missing from the demonstrations can earn reward. To judge one decision, we need to compare what happened with **what this policy usually earns from that prefix**.

## Intuition & Visual Walkthrough

Suppose the only reward is a final pass (1) or fail (0), with no discount. At one prefix the model can start either of two solution paths. Imagine replaying each branch many times with the same policy for the remaining tokens.

```text
prefix s
  +-- a  (p = 0.75) -->  8 passes / 10 continuations
  +-- b  (p = 0.25) -->  4 passes / 10 continuations
```

Treat those rates as estimates. Before the draw, success probability is $0.75(0.8)+0.25(0.4)=0.7$. Choosing $a$ raises it by $0.1$; choosing $b$ lowers it by $0.3$. A lucky $b$ can still pass. The observed return on that run is 1, not the branch average 0.4.

## Core Mathematics & Algorithm

### The interaction contract

A Markov Decision Process (MDP) is $\mathcal{M}=(\mathcal{S},\mathcal{A},P,r,\gamma)$. At step $t$, a stationary policy samples $A_t$ from $\pi(\cdot\mid S_t)$ over the action space $\mathcal{A}$. The environment returns a scalar $R_{t+1}$ and a new state in $\mathcal{S}$. For the pre-action history $H_t$ ending in $S_t$, the state summarizes everything needed to predict the transition:

$$
\mathbb{P}(S_{t+1}=s'\mid H_t,A_t)=P(s'\mid S_t,A_t),
\qquad r(s,a)=\mathbb{E}[R_{t+1}\mid S_t=s,A_t=a].
$$

The initial distribution $\rho_0$ and policy turn this contract into a rollout. For a language model, $x\sim\mathcal{D}$ is the prompt, the state is the entire current text, and the action space is the vocabulary $\mathcal{V}$. A reward model (RLHF) or verifier (RLVR) can score the completed text. Intermediate rewards are often zero or include a KL penalty.

```text
s = sample(prompt_distribution)
for i = 1 ... max_tokens:
    y = sample(policy(s))
    next = append(s, y)
    done = (y == EOS or i == max_tokens)
    reward = token_reward(s, y)
    if done: reward += outcome(next)
    record(s, y, reward, next)
    if done: break
    s = next
```

Treat the entire response as one action instead and the same interaction becomes a contextual bandit: one prompt, one draw, one score. The token view keeps the intermediate decisions visible.

### From a path to its probability

For the state-action path $\tau=(S_0,A_0,\ldots,A_{T-1},S_T)$, marginalize out rewards. The chain rule alternates action and transition factors. The policy and Markov assumptions then remove earlier history:

$$
p_\pi(\tau)=\rho_0(S_0)\prod_{t=0}^{T-1}
\mathbb{P}(A_t\mid H_t)\mathbb{P}(S_{t+1}\mid H_t,A_t)
$$

$$
=\rho_0(S_0)\prod_{t=0}^{T-1}\pi(A_t\mid S_t)P(S_{t+1}\mid S_t,A_t).
$$

Each valid append has probability one **given the token**. Number tokens from 1, so $A_{i-1}=y_i$ and the pre-token state is $S_{i-1}=(x,y_{<i})$. Only the policy factors depend on model weights, the key to Chapter 03.

$$
p_\theta(x,y)=\rho_0(x)\prod_{i=1}^T\pi_\theta(y_i\mid x,y_{<i}).
$$

### Reward, return and value

The Discount Factor $\gamma\in[0,1]$ sets the exchange rate between now and one step later. The return starts with the reward **after** the current action. For rewards $(0,0,1)$ and $\gamma=0.9$, the returns are $(0.81,0.9,1)$.

$$
G_t=\sum_{k=0}^{T-t-1}\gamma^k R_{t+k+1}.
$$

With $|R_k|\le R_{\max}$, a geometric bound guarantees absolute convergence on an infinite horizon for $\gamma<1$:

$$
|G_t|\le\sum_{k=0}^\infty\gamma^k |R_{t+k+1}|
\le R_{\max}\lim_{N\to\infty}\frac{1-\gamma^N}{1-\gamma}
=\frac{R_{\max}}{1-\gamma}.
$$

For $T\le T_{\max}$, even at $\gamma=1$ the bound is $(T_{\max}-t)R_{\max}$. Now average over possible futures, first before and then after fixing the action:

$$
V^\pi(s)=\mathbb{E}_ {\pi}[G_t\mid S_t=s],\qquad
Q^\pi(s,a)=\mathbb{E}_\pi[G_t\mid S_t=s,A_t=a].
$$

Conditioning first on the action and then averaging over it (the tower property) recovers the pre-action prediction. Subtract that prediction to get Advantage:

$$
V^\pi(s)=\sum_a\pi(a\mid s)Q^\pi(s,a),\qquad A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s).
$$

$$
\sum_a\pi(a\mid s)A^\pi(s,a)=V^\pi(s)-V^\pi(s)\sum_a\pi(a\mid s)=0.
$$

That explains the unequal gains above: $0.75(0.1)+0.25(-0.3)=0$. Centering compares decisions on the same question, not the raw pass rates of easy and hard questions.

## Pitfalls & Practical Insights

> [!WARNING]
> Discounting changes the objective. With only a terminal reward, the first action sees $\gamma^{T-1}R_T$. A smaller discount factor can favor a shorter successful answer even when the verifier treats both answers equally.

> [!TIP]
> In token notation $r_i$ belongs to $y_i$, just as $R_i$ belongs to $A_{i-1}$. Keep EOS if sampled. A data collector pausing mid-answer is different from the task ending at a defined cap.

## Hands-On Exercises & Self-Check

Reading only. Redraw the tree with equal branch probabilities and recompute the parent value before looking at either sampled outcome.

1. Does deterministic concatenation imply a deterministic completion?
2. If both branches improve by 0.1, what happens to each advantage?

## Further Reading & Navigation

[Sutton & Barto, Ch. 3](https://www.andrew.cmu.edu/course/10-703/textbook/BartoSutton.pdf) · [InstructGPT, §3](https://arxiv.org/pdf/2203.02155)

[Algorithm sources](../../../ALGORITHMS.md)

[← Previous](../README.md) · [Next →](ch02_bellman.md)
