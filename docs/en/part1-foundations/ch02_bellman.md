[简体中文](../../zh/part1-foundations/ch02_bellman.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 02 · Bellman Equations

## Overview & Core Question

How can we value a prefix without listing every possible ending? Suppose someone gives us the correct values of all one-token extensions. We only need to score the next step and combine those numbers. A **Bellman backup** does just that. How we combine them depends on whether we want to evaluate the current policy or find a better one.

## Intuition & Visual Walkthrough

At $s$ the model can finish for 0.6 or continue for zero immediate reward to a state $u$ whose only action earns 1 and ends the episode. Let $\gamma=0.9$ and let the policy finish with probability 0.75.

```text
s -- finish   (+0.6) -----------------> terminal
s -- continue (+0.0) --> u -- (+1.0) --> terminal
```

Working backward gives $V^\pi(u)=1$. The two choices at $s$ are worth $0.6$ and $0.9$. **Evaluation** gives $0.75(0.6)+0.25(0.9)=0.675$. **Optimal control** gives $0.9$. If we start with zeros and update all states simultaneously, the first optimality sweep gives $V_1(s)=0.6$. Only the second sweep sees the reward through $u$.

## Core Mathematics & Algorithm

### Bellman expectation equations

Pull out the first term of the return and relabel the rest with $m=k-1$. This identity holds on each path, before taking any expectations:

$$
G_t=R_{t+1}+\gamma\sum_{m=0}^{T-t-2}\gamma^m R_{t+m+2}
=R_{t+1}+\gamma G_{t+1},\qquad G_T=0.
$$

Fix $(s,a)$ and take expectations. The first term gives $r(s,a)$. Condition the second on $S_{t+1}=s'$: by the Markov property the past no longer changes the expected continuation, so the inner mean is $V^\pi(s')$.

$$
Q^\pi(s,a)=r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V^\pi(s').
$$

Average over the **current** action for the state equation; expand the value over the **next** action for the action equation:

$$
V^\pi(s)=\sum_a\pi(a\mid s)\left[r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V^\pi(s')\right].
$$

$$
Q^\pi(s,a)=r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)\sum_b\pi(b\mid s')Q^\pi(s',b).
$$

For token generation, appending a chosen token fixes the successor. Only the token draw remains to be averaged for deterministic rewards:

$$
V^\pi(x,y_{<t})=\mathbb{E}_ {y_t\sim\pi(\cdot\mid x,y_{<t})}
[r_t+\gamma V^\pi(x,y_{\le t})].
$$

For $\gamma=1$ and zero intermediate reward, prefix values form a martingale before payout: the next prediction can jump, but its conditional average is today's prediction. On a paying transition include the reward; a terminal state has no remaining value.

### Exact evaluation in a finite table

Average rewards and transitions under the policy. Each row of $P^\pi$ sums to $\sum_a\pi(a\mid s)\cdot 1=1$ when terminal states are included as absorbing states with zero reward.

$$
r^\pi(s)=\sum_a\pi(a\mid s)r(s,a),\qquad
P^\pi(s,s')=\sum_a\pi(a\mid s)P(s'\mid s,a).
$$

$$
V^\pi=r^\pi+\gamma P^\pi V^\pi
\quad\Longleftrightarrow\quad (I-\gamma P^\pi)V^\pi=r^\pi.
$$

Why does the inverse exist for $\gamma<1$? Put $M=\gamma P^\pi$. Nonnegative rows give $\Vert P^\pi\Vert_\infty=1$, so $\Vert M^k\Vert_\infty\le\gamma^k$. Multiplication cancels every interior power:

$$
(I-M)\sum_{k=0}^{N-1}M^k=I-M^N.
$$

The series converges absolutely and $M^N$ tends to zero. The Neumann series gives a useful interpretation: term $k$ is the discounted expected reward after $k$ transitions.

$$
V^\pi=(I-\gamma P^\pi)^{-1}r^\pi
=\sum_{k=0}^\infty(\gamma P^\pi)^k r^\pi.
$$

### Optimality and fixed points

Let $V^{\star},Q^{\star}$ maximize the corresponding values over policies in a finite discounted MDP. Every policy average obeys $V^\pi(s)\le\max_a Q^\pi(s,a)\le\max_a Q^{\star}(s,a)$. Conversely, choose a maximizing first action and follow an optimal policy afterward. That achieves the upper bound, proving $V^{\star}(s)=\max_a Q^{\star}(s,a)$. Substitution gives both optimality equations:

$$
V^{\star}(s)=\max_a\left[r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V^{\star}(s')\right].
$$

$$
Q^{\star}(s,a)=r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)\max_b Q^{\star}(s',b).
$$

Notice where the maximum sits: the next action can depend on the observed successor. To iterate, define $F_V(s,a)=r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V(s')$. Then the two operators on candidate tables are

$$
(\mathcal{T}^\pi V)(s)=\sum_a\pi(a\mid s)F_V(s,a),\qquad
(\mathcal{T}^{\star} V)(s)=\max_a F_V(s,a).
$$

**Contraction proof.** Set $d=\Vert U-V\Vert_\infty=\max_s|U(s)-V(s)|$. Rewards cancel, and a probability average cannot amplify the largest difference, so $|F_U-F_V|\le\gamma d$ pointwise. Another average preserves the bound. So does a maximum, even if the winning action changes: $f(a)\le\max_b g(b)+\max_b|f(b)-g(b)|$. Maximize the left and swap $f,g$ to obtain

$$
|\max_a f(a)-\max_a g(a)|\le\max_a|f(a)-g(a)|.
$$

For either operator $\mathcal{T}$, $\Vert\mathcal{T}U-\mathcal{T}V\Vert_\infty\le\gamma d$. For $\gamma<1$, the finite table space is complete, so Banach's fixed-point theorem gives a unique solution $W$ for each operator ($V^\pi$ or $V^{\star}$). Compare each synchronous iterate to $\mathcal{T}W=W$ and repeat:

$$
\Vert V_k-W\Vert_\infty\le\gamma\Vert V_{k-1}-W\Vert_\infty
\le\gamma^k\Vert V_0-W\Vert_\infty.
$$

**Value Iteration** (synchronous sweeps, positive tolerance):

```text
V = zeros(states)
repeat:
    for s in nonterminal_states:
        new[s] = max_a F_V(s, a)
    new[terminal_states] = 0
    change = max_s abs(new[s] - V[s])
    V = copy(new)
until change < tolerance
for s in nonterminal_states:
    policy[s] = argmax_a F_V(s, a)
return V, policy
```

## Pitfalls & Practical Insights

> [!WARNING]
> At $\gamma=1$ there is no strict contraction here. For a bounded prefix tree, fix the terminal boundary and work back one depth at a time. Each layer is uniquely determined by the next. Do not invert the full absorbing-state system at discount one.

> [!NOTE]
> With $n$ states and $m$ actions, dense solving costs $O(n^3)$ and a dense sweep $O(n^2m)$. Even with cheap deterministic transitions, a single prompt can branch into $|\mathcal{V}|^T$ strings of length $T$. Sampling and learned value functions avoid storing this tree.

## Hands-On Exercises & Self-Check

Reading only. Try the opening tree again with $\gamma=0.5$ and compare a synchronous sweep with updating $u$ first in place.

1. At what discount do the two actions tie?
2. Why does a martingale allow a particular token to raise the value?

## Further Reading & Navigation

[Sutton & Barto, Ch. 3–4](https://www.andrew.cmu.edu/course/10-703/textbook/BartoSutton.pdf)

[Algorithm sources](../../../ALGORITHMS.md)

[← Previous](ch01_fundamentals.md) · [Next →](ch03_policy_gradient_baselines.md)
