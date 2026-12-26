# Algorithm sources and implementation notes

Numbers refer to [exercises](README.md#curriculum), not chapters. The unit of
comparison is the estimator or update in each exercise, not a published run.
The CPU examples use small deterministic models, population standard deviations
and explicit masks. Unless noted, training budgets and hyperparameters are
examples. A diagnostic or adaptation below is not a claim about the original
paper's training recipe.

## Foundations and supervision

| Exercise | Source | What to compare |
| --- | --- | --- |
| 01, 05 | [Sutton & Barto, §§3.3, 7.1](https://www.andrew.cmu.edu/course/10-703/textbook/BartoSutton.pdf), [GAE, §3](https://arxiv.org/pdf/1506.02438) | Stop bootstrapping at termination, not at an arbitrary sampling boundary. GAE sums TD residuals with decay gamma times lambda. |
| 02, 06, 07 | [Transformer, §3.1](https://arxiv.org/pdf/1706.03762), [InstructGPT, §3](https://arxiv.org/pdf/2203.02155) | Position i predicts token i+1. Response-only masking and one denominator across microbatches are lab conventions. |
| 03, 04 | [Williams, REINFORCE](https://people.cs.umass.edu/~barto/courses/cs687/williams92simple.pdf), [Greensmith et al.](https://jmlr.csail.mit.edu/papers/volume5/greensmith04a/greensmith04a.pdf) | Multiply the summed trajectory log probability by detached return minus baseline. The score-norm-weighted baseline and self-inclusion comparison are diagnostics. |
| 08 | [HumanEval, Eq. 1](https://arxiv.org/pdf/2107.03374), [Self-Consistency](https://arxiv.org/abs/2203.11171) | Pass@k uses the without-replacement estimator. Voting uses the most frequent answer among the first k; smallest-ID tie breaking is local. |

## Policy optimization

| Exercise | Source | What to compare |
| --- | --- | --- |
| 09, 11 | [PPO, Eqs. 7, 9](https://arxiv.org/pdf/1707.06347), [OpenAI PPO2](https://github.com/openai/baselines/blob/master/baselines/ppo2/model.py), [LM preferences](https://arxiv.org/pdf/1909.08593) | The clipped surrogate is from PPO. Clipped value regression is a PPO2 convention. The LM update adds sampled KL to rewards, whitens actor advantages only and freezes targets across epochs. |
| 10, 12 | [DeepSeekMath, §4.1](https://arxiv.org/pdf/2402.03300), [REINFORCE++, Appendix B](https://arxiv.org/pdf/2501.03262) | Compare log ratios (k1) and ratio minus one minus log ratio (k3). The exact enumeration in 12 separates estimator value from gradient through fixed samples. |
| 13, 14 | [DPO, Eq. 7](https://arxiv.org/pdf/2305.18290) | Subtract the frozen reference preference margin before scaling by beta; use sums, not means, of response log probabilities. |
| 15, 16 | [DeepSeekMath, §4.1](https://arxiv.org/pdf/2402.03300) | Outcome GRPO: group standardization, token clipping, then equal response weights. Exercise 15 isolates the surrogate; in 16 pass a reference and positive beta for the paper's direct k3 term. Default beta is zero. |
| 15, 17 | [RLOO, §2.3](https://arxiv.org/pdf/2402.14740) | Subtract the mean of the other responses, then use the summed sequence score. The step uses supplied rewards without an additional reference penalty. |
| 15, 18 | [REINFORCE++, Eqs. 1, 4-8](https://arxiv.org/pdf/2501.03262) | The base step whitens token returns globally after k1 shaping. The baseline variant in 15 centers by prompt, standardizes globally and adds a separate k2 loss. |
| 19-21 | [DAPO, Eq. 7 and §3](https://arxiv.org/pdf/2503.14476), [32B recipe](https://github.com/verl-project/verl-recipe/blob/main/dapo/run_dapo_qwen2.5_32b.sh), [trainer](https://github.com/verl-project/verl-recipe/blob/main/dapo/dapo_ray_trainer.py) | Filter and refill by accuracy, compute advantages from shaped scores, clip asymmetrically and average over retained tokens. Exercise 19 derives the sampling distribution; retrying a fixed prompt is a counterfactual. |
| 20, 22 | [Dr. GRPO, Listing 1](https://arxiv.org/pdf/2503.20783) | Center only; divide by the fixed generation budget times response count, not realized token count. |
| 20, 23 | [GSPO, Eq. 5 and experiments](https://arxiv.org/pdf/2507.18071) | Exponentiate the mean valid log ratio and clip once per response. Step defaults are the reported lower and upper tolerances (0.0003, 0.0004); a scalar requests symmetric clipping. |
| 20, 24 | [MiniMax-M1, Eq. 4](https://arxiv.org/pdf/2506.13585) | CISPO detaches the capped token weight, not the log probability. The experiment disables the lower bound. The step isolates this update, not the paper's additional dynamic sampling and length shaping. |

### DAPO verifier contract

For the paper's binary task, return two tensors per batch of shape [B, G]:

```python
return {"acc": correct, "score": 2 * correct.float() - 1}
```

Only `acc` controls selection. A length penalty cannot rescue all-pass or
all-fail groups. The single-tensor interface uses raw scores for both roles;
it is equivalent for selection only when score variation tracks correctness.
Changing from +/-1 to 0/1 changes the relative strength of the length penalty.
The lab uses a finite reserve and masks unfilled slots instead of running a
distributed sampling loop.

## Distillation, reward models and off-policy updates

| Exercise | Source | What to compare |
| --- | --- | --- |
| 25, 26 | [GKD](https://arxiv.org/pdf/2306.13649), [On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/), [MOPD, §3](https://arxiv.org/pdf/2606.30406) | Step 26 uses sampled-token reverse KL with a detached local advantage at fixed student prefixes. Compare with exact vocabulary KL in 25a (omit ids). Exercise 25 also contrasts local sampled log gaps with sequence reward-to-go and routes prompts to frozen teachers. The additive outcome hybrid is a lab composition. |
| 27, 28 | [InstructGPT, Eq. 1](https://arxiv.org/pdf/2203.02155), [Llama 2, §3.2.2](https://arxiv.org/html/2307.09288v2) | Bradley-Terry chosen-minus-rejected logits. Only 27 adds optional preference margins and verifier error diagnostics. The reward head reads the last response token itself. |
| 29, 30 | [TIS](https://www.opt-ml.org/papers/2025/paper116.pdf), [PPO](https://arxiv.org/pdf/1707.06347) | Cap the frozen training/rollout ratio above. Exercise 30 combines that weight with PPO clipping on current/old; it is a composition, not clipping the product. |

## Agentic and iterative learning

| Exercise | Source | What to compare |
| --- | --- | --- |
| 31, 32 | [ReAct](https://arxiv.org/pdf/2210.03629), [REINFORCE](https://people.cs.umass.edu/~barto/courses/cs687/williams92simple.pdf) | The interaction loop alternates actions and observations. The one-action-per-turn policy gradient is a lab adaptation, not a ReAct training algorithm. It assumes zero tail value at the turn budget. |
| 33, 38 | [Rejection sampling fine-tuning](https://arxiv.org/pdf/2308.01825), [STaR](https://arxiv.org/pdf/2203.14465) | Keep verified samples. Equal trajectory weighting in 33, the replay mixture and equal solved-prompt weighting in 38 are local choices. Exercise 38 separates proxy acceptance from held-out truth; it does not implement STaR rationalization. |
| 34, 35 | [DAPO](https://arxiv.org/pdf/2503.14476), [GSPO](https://arxiv.org/pdf/2507.18071) | Adaptations: mask observations, remove infrastructure faults before centering, discount by turn distance, or treat each turn as a sequence. The token and task mass comparisons are diagnostics. |
| 36 | [Tree-GRPO, Eqs. 6-7](https://arxiv.org/pdf/2509.21240), [GiGPO, §4](https://arxiv.org/pdf/2505.10978) | 36c adds within-tree and pooled prompt z-scores per trajectory. 36a is a separate child-minus-parent diagnostic. 36b uses GiGPO's standardized anchor visits within each task plus episode credit. |
| 37 | [GAE](https://arxiv.org/pdf/1506.02438), [VAPO](https://arxiv.org/pdf/2504.05118), [VinePPO](https://arxiv.org/pdf/2410.01679) | Turn-level adaptation: bootstrap at truncation but stop the trace. Critic lambda is one; actor lambda is supplied rather than scheduled. Prefix values average sampled continuations, not learned critic predictions. |
