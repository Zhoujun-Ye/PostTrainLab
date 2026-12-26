[简体中文](../../zh/part1-foundations/ch03_policy_gradient_baselines.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 03 · Policy Gradients: REINFORCE and Baselines

## Overview & Core Question

A unit test returns a bit. There is no derivative through the test or through a sampled token ID. What **is** differentiable is the probability the model assigned to that answer. REINFORCE uses this fact to update a pretrained or SFT policy directly, without fitting a table of action values for the vocabulary.

The central question is which number to multiply by each token's log-probability gradient. We'll derive three answers: the full return, Reward-to-Go, and a centered return. Their expectations can agree while individual updates look very different.

## Intuition & Visual Walkthrough

Consider a one-token answer. The correct token has probability $p=0.8$ controlled by a single logit $z$ with $p=1/(1+\exp(-z))$. Differentiating the two log probabilities gives scores $1-p$ and $-p$.

```text
            prob    R    score    R*score    (R-0.2)*score
pass        0.8     1     0.2       0.2           0.16
fail        0.2     0    -0.8       0             0.16
```

Both weighted columns average to $0.16=p(1-p)$, the exact derivative of expected reward. But the last column gives it on **every draw**. Why is the best baseline here 0.2 when the average reward is 0.8? Keep the large magnitude of the failure score in mind.

## Core Mathematics & Algorithm

### 1. Differentiate the distribution

Number tokens from 1, let $s_t=(x,y_{<t})$, and use fixed rewards with no explicit parameter dependence. For a bounded completion length and $0<\gamma\le1$, maximize

$$
J(\theta)=\mathbb{E}_ {x\sim\mathcal{D},\ y\sim\pi_\theta(\cdot\mid x)}[R(x,y)],
\qquad R(x,y)=\sum_{k=1}^T\gamma^{k-1}r_k.
$$

For a positive likelihood, $\nabla_\theta f=f\nabla_\theta\log f$. At fixed $x$, apply this identity to each completion. The log turns the product from Chapter 01 into a sum of token scores $g_t=\nabla_\theta\log\pi_\theta(y_t\mid s_t)$:

$$
\nabla_\theta\sum_y\pi_\theta(y\mid x)R(x,y)
=\sum_y\pi_\theta(y\mid x)R(x,y)\sum_t g_t
=\mathbb{E}\left[\sum_t\sum_k\gamma^{k-1}g_t r_k\mid x\right].
$$

### 2. Remove the past by causality

At a fixed prefix the mean score vanishes by normalization:

$$
\mathbb{E}[g_t\mid s_t]=\sum_{v\in\mathcal{V}}\pi_\theta(v\mid s_t)
\nabla_\theta\log\pi_\theta(v\mid s_t)
=\nabla_\theta\sum_v\pi_\theta(v\mid s_t)=0.
$$

For $k<t$, sum over suffixes first: their conditional probabilities add to one. The prefix already determines $r_k$, so $\mathbb{E}[g_t r_k]=\mathbb{E}[r_k\mathbb{E}[g_t\mid s_t]]=0$. These products are noisy, not necessarily zero on one path. For the surviving terms split $\gamma^{k-1}=\gamma^{t-1}\gamma^{k-t}$. Averaging over prompts yields the **token-level Policy Gradient theorem**:

$$
G_t=\sum_{k=t}^T\gamma^{k-t}r_k,\qquad
\nabla_\theta J=\mathbb{E}\left[\sum_{t=1}^T\gamma^{t-1}g_t G_t\right].
$$

For rewards $(2,4)$ and $\gamma=0.5$, the returns-to-go are $(4,4)$ but the gradient weights are $(4,2)$. With only a terminal reward and $\gamma=1$, every token gets the same outcome. Each still has its own score vector.

### 3. Subtract an independent baseline

A prefix-only number satisfies $\mathbb{E}[g_t b(s_t)\mid s_t]=b(s_t)\mathbb{E}[g_t\mid s_t]=0$. Averaging over prefixes preserves zero. Hence replacing $G_t$ by $G_t-b(s_t)$ leaves the expected gradient unchanged. With $b=V^\pi$, conditioning on $(s_t,y_t)$ gives $Q^\pi(s_t,y_t)-V^\pi(s_t)=A^\pi(s_t,y_t)$ in expectation.

For gradient ascent $\theta\gets\theta+\alpha\hat{g}$, minimize the following surrogate on fixed on-policy samples. Stop-gradient $\mathrm{sg}$ keeps the number but blocks its derivative. Set $b=0$ for plain REINFORCE.

$$
L=-\frac{1}{B}\sum_{i=1}^B\sum_{t=1}^{T_i}\gamma^{t-1}
\mathrm{sg}[G_{i,t}-b(s_{i,t})]\log\pi_\theta(y_{i,t}\mid s_{i,t}).
$$

```text
repeat:
    prompts = sample(dataset, B)
    answers, mask = rollout_without_grad(policy, prompts)
    r = token_rewards(answers, mask)  # include terminal score
    for each response i:
        G = 0
        for t = last_valid(i) ... 1:
            G = r[i,t] + gamma * G
            weight[i,t] = gamma**(t-1) * (G - baseline(prefix[i,t]))
    logp = replay_with_grad(policy, prompts, answers)
    loss = -sum_valid(stop_gradient(weight) * logp, mask) / B
    zero_grad(); backward(loss); step()
```

### 4. Which baseline minimizes variance?

At one state and one step, put $h=g(G-b)$ and $w=\Vert g\Vert_2^2$. The trace of the conditional covariance is $\mathbb{E}[\Vert h\Vert_2^2\mid s]-\Vert\mathbb{E}[h\mid s]\Vert_2^2$. Its second term is independent of $b$. Differentiate the first:

$$
\frac{d}{db}\mathbb{E}[w(G-b)^2\mid s]
=2b\mathbb{E}[w\mid s]-2\mathbb{E}[wG\mid s].
$$

The curvature is $2\mathbb{E}[w\mid s]$. When positive, the unique minimizer and its gap from the value baseline are

$$
b^{\star}(s)=\frac{\mathbb{E}[wG\mid s]}{\mathbb{E}[w\mid s]},\qquad
b^{\star}(s)-V^\pi(s)=\frac{\mathrm{Cov}(w,G\mid s)}{\mathbb{E}[w\mid s]}.
$$

In the example the ratio is $0.032/0.16=0.2$. Large failure gradients make errors on failures expensive. Computing individual gradient norms for an LLM is costly, so a learned prefix value is a practical alternative, not a universal variance optimum.

### 5. Sharing information across responses

For $B\ge2$ independent draws from one prompt, hold the other responses fixed. Their leave-one-out (LOO) mean $\bar{R}_{-i}$ is independent of draw $i$ given the prompt, so the score argument applies. The inclusive mean instead gives

$$
R_i-\bar{R}=R_i-\frac{R_i+(B-1)\bar{R}_ {-i}}{B}
=\frac{B-1}{B}(R_i-\bar{R}_{-i}).
$$

The expected sequence gradient shrinks by that same factor. For scores of 1 and 0 the centered rewards are $\pm0.5$ instead of $\pm1$. Another cheap option is a scalar EMA: use the old baseline first, **then** update $b\gets\beta b+(1-\beta)\bar{R}$ with $\beta$ typically 0.9 to 0.999. It misses differences between prompts and positions.

## Pitfalls & Practical Insights

> [!WARNING]
> **Positive weight does not guarantee higher probability.** For sequence scores $g_i$ and ascent step $\eta\sum_j w_jg_j$, a first-order expansion gives the expression below. Other samples can oppose the self term through shared parameters. Even an offset that cancels in expectation changes a finite batch.

$$
\Delta\log\pi_\theta(y_i\mid x_i)\approx
\eta w_i\Vert g_i\Vert_2^2+\eta\sum_{j\ne i}w_j g_i^\top g_j.
$$

> [!WARNING]
> Detaching the inclusive mean does not make it independent. Likewise, fitting an optimal baseline on the same observations is a diagnostic, not proof of unbiasedness.

> [!NOTE]
> Binary reward variance $p(1-p)$ peaks at pass rate 0.5. For $0<p<1$, split the sequence score $g$ by outcome to see why contrast alone is insufficient. Equal conditional means give no direction. At $p=0$ or $1$, exact centering removes every contribution; an inaccurate constant can leave noise.

$$
\mathbb{E}[(R-p)g\mid x]=p(1-p)
\left(\mathbb{E}[g\mid x,R=1]-\mathbb{E}[g\mid x,R=0]\right).
$$

## Hands-On Exercises & Self-Check

**[01_returns.py](../../../exercises/01_returns.py)** · [Tests](../../../tests/test_01_returns.py) · [Reference](../../../reference/01_returns.py)

`discounted_returns` scans unpadded `[B,T]` rows backward. Seed with `bootstrap` of shape `[B]` at an open boundary. At termination keep that reward but discard the carry. Return detached values.

**[02_response_log_probs.py](../../../exercises/02_response_log_probs.py)** · [Tests](../../../tests/test_02_response_log_probs.py) · [Reference](../../../reference/02_response_log_probs.py)

`response_log_probs` aligns output to token IDs: logits at column `t-1` predict column `t`. Include EOS; first column, prompt, padding and empty responses score exactly zero. Select valid predictions **before** log-softmax so unused nonfinite logits have zero gradient. Promote FP16/BF16 to FP32, otherwise preserve dtype.

**[03_reinforce.py](../../../exercises/03_reinforce.py)** · [Tests](../../../tests/test_03_reinforce.py) · [Reference](../../../reference/03_reinforce.py)

`reinforce_loss` uses detached terminal rewards minus an external scalar, sums valid log probabilities per response and averages over responses, not tokens. `optimal_baseline` returns a detached weighted scalar (zero if all scores vanish). `centered_gradients` returns detached mean ascent vectors in inclusive, then LOO order; reject fewer than two samples with `ValueError`.

**[04_reinforce_step.py](../../../exercises/04_reinforce_step.py)** · [Tests](../../../tests/test_04_reinforce_step.py) · [Reference](../../../reference/04_reinforce_step.py)

`reinforce_step` is standalone. Repeat each unpadded prompt consecutively `G` times. Without gradients, call `torch.multinomial(probs, 1, generator=generator)` for all rows on each of `T` draws, even finished rows. Keep EOS 0, mask later draws. Call `verify(ids, mask)` once on `[B,G,T]`. Broadcast raw scores without a baseline. Freeze old log probabilities; replay the full prompt and response in one differentiable forward (`P-1+t` predicts response index `t`). Divide logits by the same temperature both times; compute probabilities, scores and losses in FP32.

Reject invalid sizes, nonpositive or nonfinite temperature and nonfinite used scores with `ValueError` before updating. Clear gradients, backpropagate the negative response mean and step once. Return detached `ids`, boolean `mask`, `old_log_probs`, `advantages` of shape `[B,G,T]` (masked entries zero except IDs) and pre-step `losses` of shape `[1]`.

Run from the repository root against the learner implementations:

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 1
POSTTRAINLAB_TARGET=exercises bash run-test 2
POSTTRAINLAB_TARGET=exercises bash run-test 3
POSTTRAINLAB_TARGET=exercises bash run-test 4
```

1. Which step of the zero-mean proof fails if a baseline sees the current token?
2. Why does dividing each sequence score by its own length change the update?

## Further Reading & Navigation

[Williams, REINFORCE](https://people.cs.umass.edu/~barto/courses/cs687/williams92simple.pdf) · [Greensmith et al., Variance Reduction](https://jmlr.csail.mit.edu/papers/volume5/greensmith04a/greensmith04a.pdf) · [RLOO, §2.3](https://arxiv.org/pdf/2402.14740)

[Algorithm sources](../../../ALGORITHMS.md)

[← Previous](ch02_bellman.md) · [Next →](ch04_value_td_actor_critic.md)
