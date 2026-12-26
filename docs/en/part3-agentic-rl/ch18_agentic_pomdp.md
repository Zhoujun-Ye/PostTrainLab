[简体中文](../../zh/part3-agentic-rl/ch18_agentic_pomdp.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 18 · Agentic POMDPs and Observation Masking

## 1. Overview & Core Question

A test prints `expected 4, got 3`. The agent changes a boundary condition and passes. **Should success make the model more likely to print that error, or more likely to act on it?** The answer follows from who sampled each token, not from which words were useful.

In single-turn RLVR, treating a complete answer as one action gives a contextual bandit. Even a 32K-token answer gets no intervening evidence. In Agentic RL, a two-word query can change the next decision. A training example now needs a starting state, tools and a verifier alongside the instruction.

## 2. Intuition & Visual Walkthrough

```mermaid
flowchart LR
 X["Prompt x (0)"] --> A["Run tests (1)"] --> O["Failure log (0)"] --> B["Edit and submit (1)"] --> V["Verifier: 0 or 1"]
 classDef act fill:#ccfbef,stroke:#087568,color:#123
 classDef obs fill:#fff1ca,stroke:#bf8100,color:#123
 class A,B act
 class O obs
```

Parentheses give the **Action Mask**, not reward. Unroll each box into tokens and repeat its bit. A sampled EOS belongs to the agent; a separator inserted by the harness does not. Even identical text can have opposite masks.

Suppose the bug is equally likely in the parser or the counter. A diagnostic points to the counter with probability 0.9 for counter bugs and 0.1 for parser bugs. After that report, the posterior for the counter is $0.9/(0.9+0.1)=0.9$. Nothing on disk changed. The best one-shot fix just went from a coin flip to a 90% bet, assuming either targeted fix works when correctly chosen.

## 3. Core Mathematics & Algorithm

### History and Belief State

Write $s_k$ for the hidden environment state before turn $k$. The repository includes files the agent has never opened. This gap between state and visible history makes the problem a partially observable Markov decision process (POMDP).

$$
\tau=(x,a_1,o_1,\ldots,a_T,o_T),\quad
h_1=(x),\quad h_{k+1}=(h_k,a_k,o_k).
$$

Let $K(o,s'\mid s,a)$ jointly describe the reply and next state. Start with $b_1(s)=P_{\mathcal{E}}(s\mid x)$. Given $h_k$, sampling $a_k$ reveals nothing extra about $s_k$ because the policy sees only $h_k$. Thus the joint prediction, observation likelihood and posterior are, in order:

$$
F_k(o,s')=\sum_s b_k(s)K(o,s'\mid s,a_k),\qquad
P_{\mathcal{E}}(o\mid h_k,a_k)=\sum_{s'}F_k(o,s').
$$

$$
b_{k+1}(s')=\frac{F_k(o_k,s')}{\sum_u F_k(o_k,u)}.
$$

This is Bayes' rule: keep the slice matching the actual reply and renormalize. It describes the information available, not a requirement to enumerate repositories in code.

### Trajectory Factorization

$$
P_\theta(\tau,s_{1:T+1}\mid x)=b_1(s_1)
\prod_{k=1}^T\pi_\theta(a_k\mid h_k)K(o_k,s_{k+1}\mid s_k,a_k).
$$

Sum over hidden paths. All paths compatible with this transcript have the same policy factors, so pull them outside the sum. The belief recursion evaluates the remaining sum one observation at a time:

$$
P_\theta(\tau\mid x)=\prod_{k=1}^T
\pi_\theta(a_k\mid h_k)P_{\mathcal{E}}(o_k\mid h_k,a_k).
$$

At a **fixed** history and action the second factor has no policy parameters, by induction from $b_1$. Changing the policy still changes which histories occur. For fixed reward and $J=\mathbb{E}[R(\tau)]$, use $\nabla P=P\nabla\log P$ and expand each action autoregressively:

$$
\nabla_\theta J=\mathbb{E}[R(\tau)\nabla_\theta\log P_\theta(\tau\mid x)],\qquad
\nabla_\theta\log P_\theta(\tau\mid x)=
\sum_{k=1}^T\sum_{j=1}^{|a_k|}\nabla_\theta\log\pi_\theta(a_{k,j}\mid h_k,a_{k,<j}).
$$

Flatten to $z_{1:L}$. At a policy position the conditional mean score is $\sum_v\nabla_\theta\pi_\theta(v\mid z_{<t})=\nabla_\theta 1=0$. Multiplying by a prefix-only baseline $c$ preserves zero, so subtracting it gives the exact identity

$$
\nabla_\theta J=\mathbb{E}\left[\sum_{t=1}^L m_t
(R(\tau)-c(z_{<t}))\nabla_\theta\log\pi_\theta(z_t\mid z_{<t})\right].
$$

Replacing the difference by an estimated group or turn advantage gives a practical estimator. The proof above does not automatically cover a baseline that includes the sampled action's own reward.

## 4. Pitfalls & Practical Insights

> [!WARNING]
> Observation Masking removes a prediction target, not attention to the log. Later action losses still backpropagate through representations of the log. Align the mask with the **target**, not the preceding logit position.

> [!TIP]
> Diagnose three failures separately. No successes even with evidence suggests a support problem. Two indistinguishable histories requiring opposite fixes call for a better observation. A good inspection punished for a bad final edit calls for finer credit assignment.

> [!NOTE]
> A fixed plan-act-review loop can steady a beginner but rule out immediate backtracking. Keep isolation and safety constraints firm; leave inspection order learnable where possible.

## 5. Hands-On Exercises & Self-Check

[31_agentic_rollout.py](../../../exercises/31_agentic_rollout.py) · [Tests](../../../tests/test_31_agentic_rollout.py) · [Reference](../../../reference/31_agentic_rollout.py)

In `collect_rollout`, raise `ValueError` for `max_turns < 1` before reset. Reset once, pass immutable full histories to the policy and keep the last transition. Stop on either flag or the budget; true termination takes precedence, otherwise budget exhaustion is truncation. Use only the supplied in-memory objects.

`action_mask` returns boolean `[B,T]`: roles `[0,1,2,1,3]` become `[False,True,False,True,False]` (control, action, tool, sampled EOS, padding).

```bash
bash run-test 31
```

1. Why can a zero-reward read change the optimal next action?
2. Which step in the derivation breaks if the policy sees hidden files outside the recorded history?

## 6. Further Reading & Navigation

[ReAct](https://arxiv.org/abs/2210.03629) · [REINFORCE](https://people.cs.umass.edu/~barto/courses/cs687/williams92simple.pdf) · [ALGORITHMS.md](../../../ALGORITHMS.md)

[Previous · 17](../part2-post-training/ch17_rl_systems_infra.md) · [Next · 19](ch19_agentic_environments.md)
