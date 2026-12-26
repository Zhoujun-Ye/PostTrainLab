[简体中文](../../zh/part3-agentic-rl/ch21_agentic_coldstart.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 21 · Cold Starts, RFT, and Error Recovery

## 1. Overview & Core Question

A teacher always opens the right file. A student opens the wrong one and sees `file not found`. The teacher's perfect demonstrations say nothing about this prefix. **What should the student do on the very next turn?** Cold Start training needs to make a winning path reachable from the histories the student actually visits.

## 2. Intuition & Visual Walkthrough

```mermaid
flowchart TD
 X["Find the config"] --> A["Open correct path"] --> V["Verified success"]
 X --> B["Open wrong path"] --> O["Environment: file not found"]
 O --> C["List directory and retry"] --> V
 O --> D["Repeat same call until timeout"] --> F["Reject trajectory"]
 V --> K["Keep both paths: action targets only"]
```

Deleting the failed call and its reply from the middle branch makes listing the directory look spontaneous. Keeping them teaches **Error Recovery** in context. The error message conditions the retry but is not itself a label. The failed call is an action and, under plain RFT, it too gets imitated. This is a real trade-off of selecting whole trajectories.

## 3. Core Mathematics & Algorithm

### Getting the first contrast

Let $\mathcal{T}^+(x)=\lbrace\tau:R(\tau)=1\rbrace$ and $p=P_{\theta_{\mathrm{old}}}(\mathcal{T}^+(x)\mid x)$. If every winning path requires an action with zero sampling probability, $p=0$. All returns and centered advantages then vanish, as does the sampled outcome gradient. For $G$ independent attempts:

$$
P(\text{no pass})=(1-p)^G,\qquad
P(\text{mixed})=1-(1-p)^G-p^G.
$$

Even at $p=0.01$, eight attempts miss every success about 92% of the time. The scale $1/G$ is a sampling heuristic, not a hard cutoff. At the opposite extreme, perfect imitation of a single winning script also eliminates contrast on deterministic tasks.

### Why clean cloning compounds errors

Behavior cloning optimizes on expert histories $d_{\pi^{\star}}$, but deployment samples student histories. If the conditional chance of leaving the expert path is $\varepsilon$ at every still-clean step, survival is $(1-\varepsilon)^T$ by the chain rule. With only an upper bound on error this is a **lower bound** on survival. At 2% over 50 turns, survival in the constant-rate example is about 36%.

After a first deviation the remaining decisions can all go wrong. By step $k$ the chance of deviation is at most $k\varepsilon$. Summing bounded per-step excess costs gives the familiar worst-case scaling, not a quadratic probability of terminal failure:

$$
\sum_{k=1}^T k\varepsilon=\frac{\varepsilon T(T+1)}{2}=O(\varepsilon T^2).
$$

### Rejection sampling fine-tuning (RFT)

Sample the base policy or teacher in the live sandbox and keep verified successes. For $p_{\mathrm{base}}(x)>0$ this samples a conditional distribution:

$$
q^{\star}(\tau\mid x)=
\frac{P_{\pi_{\mathrm{base}}}(\tau\mid x)\thinspace\mathbf{1}[R(\tau)=1]}
{p_{\mathrm{base}}(x)}.
$$

Freeze that target. Expand forward KL using Chapter 18's trajectory factorization:

$$
D_{\mathrm{KL}}(q^{\star} \parallel P_\theta)
=\mathbb{E}_ {q^{\star}}\left[\log q^{\star}-\sum_k\log P_{\mathcal{E}}(o_k\mid h_k,a_k)
-\sum_k\log\pi_\theta(a_k\mid h_k)\right].
$$

$$
D_{\mathrm{KL}}(q^{\star} \parallel P_\theta)=C-
\mathbb{E}_ {q^{\star}}\left[\sum_t m_t\log\pi_\theta(z_t\mid z_{<t})\right].
$$

The first two terms go into $C$ because neither changes with the student. Thus the trainable term is masked negative log-likelihood (NLL). Missing any positive-mass target path entirely gives infinite forward KL. This favors covering diverse successes but cannot invent a recovery absent from the sample.

### On-policy distillation (OPD)

Another way to reach realistic errors is to let the student act and ask a stronger teacher to score the sampled action tokens. Use a dense reverse-KL signal in the masked gradient:

$$
\hat{A}_ {t}^{\mathrm{OPD}}=\log\pi_{\mathrm{teach}}(z_t\mid z_{<t})
-\log\pi_{\theta_{\mathrm{old}}}(z_t\mid z_{<t}).
$$

If the teacher saw a longer log or a different tool schema, this compares different decisions. Score the same token on exactly the same prefix, including failures.

## 4. Pitfalls & Practical Insights

> [!WARNING]
> At zero base pass rate the RFT denominator vanishes. Use a stronger demonstrator or start from valid intermediate snapshots, then move the start back toward the original task. Report full-start success separately.

> [!TIP]
> Track mixed groups and distinct tool sequences alongside token entropy. Ten paraphrases of the same plan may have high lexical diversity but offer no new recovery strategy.

## 5. Hands-On Exercises & Self-Check

[33_agentic_replay.py](../../../exercises/33_agentic_replay.py) · [Tests](../../../tests/test_33_agentic_replay.py) · [Reference](../../../reference/33_agentic_replay.py)

In `rft_loss`, keep verified rows with $N_i=\sum_t m_{i,t}>0$ in set $I$. The exercise deliberately **averages within each trajectory** before averaging rows, unlike the sum in the exact KL. Two paths of lengths 2 and 8 with mean NLLs 1 and 3 yield 2, not the pooled-token mean 2.6.

$$
L_{\mathrm{RFT}}=-\frac{1}{|I|}\sum_{i\in I}\frac{1}{N_i}\sum_t m_{i,t}\log p_{i,t},
\qquad L=L_{\mathrm{online}}+wL_{\mathrm{RFT}}.
$$

Return a differentiable zero if $I$ is empty. In `hybrid_replay_loss` keep the supplied online loss intact and add weighted replay NLL separately. Both branches need gradients. Old successes are not fresh group members.

```bash
bash run-test 33
```

1. Which parts of a recovered trajectory disappear from the NLL but remain visible to the policy?
2. Why might higher cold-start accuracy leave fewer useful groups for RL?

## 6. Further Reading & Navigation

[RFT](https://arxiv.org/abs/2308.01825) · [STaR](https://arxiv.org/abs/2203.14465) · [DAgger](https://arxiv.org/abs/1011.0686) · [ALGORITHMS.md](../../../ALGORITHMS.md)

[Previous · 20](ch20_agentic_selfplay_worldmodels.md) · [Next · 22](ch22_agentic_mt_grpo.md)
