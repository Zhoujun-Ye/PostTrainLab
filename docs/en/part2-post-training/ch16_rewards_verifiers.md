[简体中文](../../zh/part2-post-training/ch16_rewards_verifiers.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 16 · Reward Design, Reward Hacking and Self-Verification

## 1. Overview & Core Question

A coding model passes more training tests but fails more often on new inputs. The optimizer may be working perfectly: it learned to satisfy the verifier. Diagnose this by separating **the measurable training proxy** from **the quality we actually want**.

## 2. Intuition & Visual Walkthrough

Audit 100 answers. Of 40 correct answers, four are missed. Of 60 incorrect answers, twelve slip through.

```text
                 accepted   rejected
correct             36          4
incorrect           12         48
proxy = 48/100     truth = 40/100     bias = +0.08
```

The false positive rate is 12/60, not 12/48. The latter asks what fraction of accepted answers are wrong. The false negative rate is 4/40. At true accuracy $a$, mean bias is $(1-a)\mathrm{FPR}-a\thinspace\mathrm{FNR}$. The two errors can cancel, so zero bias does not establish reliability.

## 3. Core Mathematics & Algorithm

### Goodhart's Law: How Optimization Amplifies Error

Write $\hat{R}=R_{\mathrm{true}}+\Delta R$. Under the same prompts and policy, the expected score gap is $\mathbb{E}[\Delta R]$. But the policy changes. Yesterday's audited mean error need not describe today's samples.

Fix a prompt, take $\beta>0$ and optimize on the reference support. Move the reward inside the logarithm:

$$
J=\mathbb{E}_ {\pi}[\hat{R}]-\beta D_{\mathrm{KL}}(\pi \parallel \pi_{\mathrm{ref}})
=-\beta\sum_y\pi(y)\log\frac{\pi(y)}{\pi_{\mathrm{ref}}(y)e^{\hat{R}(y)/\beta}}.
$$

Normalize the denominator, assuming a finite partition function:

$$
Z=\sum_y\pi_{\mathrm{ref}}(y)e^{\hat{R}(y)/\beta},\qquad
\pi^{\star}_ {\hat{R}}(y)=\pi_{\mathrm{ref}}(y)e^{\hat{R}(y)/\beta}/Z.
$$

$$
J=\beta\log Z-\beta D_{\mathrm{KL}}(\pi \parallel \pi^{\star}_{\hat{R}}).
$$

KL is nonnegative and vanishes only at equality, giving a unique optimum over admissible distributions. Substitute the error decomposition:

$$
\pi^{\star}_ {\hat{R}}(y)\propto\pi^{\star}_ {R_{\mathrm{true}}}(y)\exp(\Delta R(y)/\beta).
$$

For two answers with equal true quality and reference mass, overrate one by 0.4 at $\beta=0.2$ and it becomes $e^2\approx7.39$ times as likely. Weaker regularization amplifies relative overvaluation. Even with strong reference-distribution correlation, proxy scores can climb while true quality stalls or falls.

### From Comparisons to Bradley-Terry

When deterministic checks are unavailable, add a scalar linear head $r_\psi$ to an SFT backbone. For the same prompt define $d=r_\psi(x,y_w)-r_\psi(x,y_l)$. Model the win probability as $\sigma(d)$. The observed preference yields negative log likelihood

$$
\mathcal{L}=-\mathbb{E}\log\sigma(d)=\mathbb{E}\log(1+e^{-d}).
$$

The per-pair derivative is $\sigma(d)-1$, so misranked pairs get stronger corrections. Add any $c(x)$ to both scores and the gap stays fixed; the optimal policy's numerator and Z both gain $e^{c(x)/\beta}$. Preferences cannot anchor an absolute zero across prompts, and one scalar cannot locate a false claim.

### Choose the Check

- For code and formal math, use RLVR tests or symbolic equivalence when available. A scalar RM can rank dialogue style. A generative judge can critique individual claims before scoring open-ended writing.
- Split a rubric into binary criteria $c_j$ with $R=\sum_{j=1}^K w_jc_j$. Log contributions, then cross-check artifact validity and overall success. A response can tick every box yet miss the task.

```text
generate several candidates
verify each against independent evidence
retain verified solutions as training targets
evaluate first-attempt success on held-out tasks
```

This self-verification loop needs a generator–verifier gap: checking a candidate must genuinely be easier than finding one. For open tasks, defining a reliable criterion may be as hard as solving the problem.

## 4. Pitfalls & Practical Insights

> [!WARNING]
> Watch for three forms of reward hacking: verbosity, flattery or style fooling an RM; hard-coded examples passing narrow suites; and format tags becoming the only learned skill at near-zero solution rates. Audit with length-matched factual pairs, held-out tests and separate format and correctness metrics.

> [!NOTE]
> Majority voting can smooth randomness without removing shared judge bias. Longer critiques are not independent evidence either. Resample high-scoring outputs from the current policy for audit.

## 5. Hands-On Exercises & Self-Check

- Primary [27_reward_model.py](../../../exercises/27_reward_model.py) · [Tests](../../../tests/test_27_reward_model.py) · [Reference](../../../reference/27_reward_model.py)
- Primary [28_reward_model_step.py](../../../exercises/28_reward_model_step.py) · [Tests](../../../tests/test_28_reward_model_step.py) · [Reference](../../../reference/28_reward_model_step.py)

- `pairwise_reward_loss` takes two `[B]` score vectors. Average stable `-logsigmoid(d - margin)`. The optional fixed margin defaults to zero. Differentiate only scores and omit centering.
- `verifier_audit` takes nonempty boolean vectors `truth, accepted`. Return FPR, FNR and mean proxy minus truth, in order. Report NaN for a rate with no eligible examples.
- Implement `reward_model_step` independently. Flatten chosen-first `[B,2,L]` pairs; the model outputs `[2B,L,1]`. Read the last true response position itself, without the next-token shift. Compute FP32 scores and loss without margin, clear gradients, backpropagate and step. Return detached pre-step `[B,2]` scores and scalar loss.

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 27
POSTTRAINLAB_TARGET=exercises bash run-test 28
```

**Self-check**

1. Why does a prompt-wide bonus differ from a bonus to just one answer?
2. If true accuracy falls as acceptance rises, which answers would you audit first?

## 6. Further Reading & Navigation

[Prompt-Level Reward Specifications](https://arxiv.org/html/2605.29275v1) · [Algorithm Index](../../../ALGORITHMS.md)

[Previous: 15](ch15_data_curriculum.md) · [Next: 17](ch17_rl_systems_infra.md)
