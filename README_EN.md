<div align="center">

[简体中文](README.md) · **English**

<img src="assets/hello-post-training.svg" width="100%" alt="Hello Post-Training">

### Hands-on LLM post-training, from policy gradients to agentic RL

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB)
![PyTorch 2.7.1](https://img.shields.io/badge/PyTorch-2.7.1-EE4C2C)
![CPU-Only](https://img.shields.io/badge/CPU--Only-16796A)
![29 Chapters + Appendix](https://img.shields.io/badge/29_Chapters-%2B_Appendix-365A87)
![38 Exercises](https://img.shields.io/badge/38_Exercises-16796A)
![Bilingual ZH/EN](https://img.shields.io/badge/Bilingual-ZH%2FEN-365A87)

**[Start coding](#run-tests)** · **[Read online](docs/en/README.md)** · [Curriculum](#curriculum) · [Study tracks](#tracks) · [Papers and code](ALGORITHMS.md)

</div>

## Why Hello Post-Training?

A multi-GPU recipe in `trl` or `verl` can get training running while leaving one question unanswered: which tokens changed the gradient? Here you build each loss, mask, KL estimator and credit assignment update from scratch on a laptop CPU. Small tensors let you check both values and gradients by hand.

| Dimension | Heavy RL Frameworks (`trl` / `verl`) | Hello Post-Training |
| :--- | :--- | :--- |
| **Hardware** | Multi-GPU clusters, model weights & datasets | **CPU-only**, zero downloads, full suite < 1s |
| **Transparency** | Deep wrappers hide clipping, masks & KL details | **38 from-scratch PyTorch exercises**, token-level clarity |
| **Feedback Loop** | Hours of training before spotting a collapsed run | **188 unit tests + 4 demos**, exposing exact edge cases |
| **Theory ↔ Code** | Papers and production scripts drift apart | **29 chapters + Appendix A (ZH/EN)** linked 1:1 to code |

All you need is familiarity with PyTorch tensors and `backward()`. **No GPU, model weights or datasets required.**

> **Try a question first.** Two answers to one prompt both score 9. Two answers to another prompt score 0 and 2. Which of the four answers has the highest GRPO group advantage?

<details>
<summary><b>Reveal the answer from exercise 15</b></summary>

**The answer that scored 2.** GRPO compares answers to the same prompt. Both 9s match their group mean, so both advantages are zero. The other group has a mean of 1. Only the 2 beats it.

[The test for exercise 15](tests/test_15_grpo.py) sets `std_eps` to `0.25` in the denominator. Using the population standard deviation, `[0, 2]` gives `[-0.8, 0.8]` and `[9, 9]` gives `[0, 0]`. Try implementing [`group_advantages`](exercises/15_grpo.py). What if both 9s were zeros instead?

</details>

## What you'll learn

- Derive policy gradients from returns and compare the signals behind PPO, DPO and GRPO.
- Trace how clipping and normalization change gradients in three RLVR methods: DAPO, GSPO and CISPO.
- Train on student responses with OPD and distinguish search gains from improvements after distillation.
- Model tool use as a POMDP, exclude observations with Observation Masking and assign step-level credit with Tree-GRPO and GiGPO.

## Course map

```mermaid
flowchart TD
    A["I · RL Foundations: Returns · REINFORCE · TD · GAE"] --> B["II · LLM Post-Training: SFT · PPO · DPO · GRPO · DAPO · GSPO · CISPO · OPD"]
    B --> C["III · Agentic RL: POMDP · Masking · MT-GRPO · Tree-GRPO · GiGPO · VAPO"]
    C --> D["IV · Self-Improvement: Search · Verify · Distill · Grounding"]
    B -.-> E["Appendix A · Unified Objectives, Gradients & KL"]
```

<a name="tracks"></a>

## Study tracks

- **A · Full course:** Read chapters 01 to 29 in order, work through all 38 exercises, then revisit gradients in Appendix A.
- **B · Interviews and RLVR:** Read 03, 05 and 07 to 12. Use exercises 12, 15 and 20 to explain KL, group baselines and clipping.
- **C · Agentic RL:** Start with group comparisons in 09, then read 18 to 26. Trace rewards back to individual actions in exercises 31 to 37.

<a name="run-tests"></a>

## Five-minute quick start

Use [uv](https://docs.astral.sh/uv/) to set up Python 3.11 and PyTorch 2.7.1 in a local environment:

```bash
git clone https://github.com/Zhoujun-Ye/hello-post-training.git
cd hello-post-training
uv sync --python 3.11
POSTTRAINLAB_TARGET=reference bash run-test 1
```

An `OK` means the reference solution passed. Now try it yourself:

1. Open [exercise 1](exercises/01_returns.py), read the docstring for `discounted_returns`, and replace the `TODO`.
2. Run `POSTTRAINLAB_TARGET=exercises bash run-test 1` to check your code. Stuck? Read the [test case](tests/test_01_returns.py) before comparing your code with the [worked solution](reference/01_returns.py).
3. Move on to [exercise 2](exercises/02_response_log_probs.py) to compute log probabilities for each response token. Change the number in the command to `2`.

<details>
<summary>How do I keep my answers separate or run the whole suite?</summary>

Run `test -e personal || cp -R exercises personal` once from the repository root. Work in the Git-ignored `personal/` directory and check your code with `POSTTRAINLAB_TARGET=personal bash run-test 1`.

Omit the number to run all tests. For example, `POSTTRAINLAB_TARGET=reference bash run-test` checks every worked solution. By default, `bash run-test` checks `exercises/` and raises `NotImplementedError` for unfinished exercises.

</details>

**CPU walkthroughs (< 1s each, see [examples/README.md](examples/README.md))**

```bash
.venv/bin/python examples/02_rlvr_compare.py
```

- [examples/01_baseline_variance.py](examples/01_baseline_variance.py) · Compare raw, mean, and score-weighted baselines on gradient variance
- [examples/02_rlvr_compare.py](examples/02_rlvr_compare.py) · Compare GRPO length bias and PPO / DAPO / GSPO / CISPO clipping gradients
- [examples/03_agentic_mask_effect.py](examples/03_agentic_mask_effect.py) · Compare Observation Masking ON/OFF and token- vs turn-level task shares
- [examples/04_search_distill_loop.py](examples/04_search_distill_loop.py) · Compare grounded verification vs proxy-reward Goodhart collapse

<a name="curriculum"></a>

## Curriculum

[RL foundations](#foundations) · [LLM post-training](#post-training) · [Agentic RL](#agentic-rl) · [Recursive self-improvement](#rsi) · [Appendix A](#appendix)

All 29 chapters and Appendix A are available in both Chinese and English Markdown, linked directly to the 38 PyTorch exercises. “Revisit” marks a different use of an existing exercise.

<a name="foundations"></a>

### I · RL foundations

When a reward arrives at the end of a trajectory, how much credit should earlier actions get? Start with discounted returns, then use a baseline to reduce variance.

| Chapter | Focus | PyTorch exercise | Check |
| :--- | :--- | :--- | :--- |
| <a name="ch-1"></a>[01 RL Fundamentals](docs/en/part1-foundations/ch01_fundamentals.md) | Reward or return? | Reading |  |
| <a name="ch-2"></a>[02 Bellman Equations](docs/en/part1-foundations/ch02_bellman.md) | How does the next state affect value? | Reading |  |
| <a name="ch-3"></a>[03 Policy Gradients and Baselines](docs/en/part1-foundations/ch03_policy_gradient_baselines.md) | Why does a baseline reduce variance? | [1. Discounted Returns](exercises/01_returns.py) | [Tests](tests/test_01_returns.py) [Solution](reference/01_returns.py) |
|  | | [2. Response Log Probabilities](exercises/02_response_log_probs.py) | [Tests](tests/test_02_response_log_probs.py) [Solution](reference/02_response_log_probs.py) |
|  | | [3. REINFORCE and Baselines](exercises/03_reinforce.py) | [Tests](tests/test_03_reinforce.py) [Solution](reference/03_reinforce.py) |
|  | | [4. REINFORCE Step](exercises/04_reinforce_step.py) | [Tests](tests/test_04_reinforce_step.py) [Solution](reference/04_reinforce_step.py) |
| <a name="ch-4"></a>[04 Value Functions, TD, and Actor-Critic](docs/en/part1-foundations/ch04_value_td_actor_critic.md) | How does TD error guide the actor? | [Revisit 5: GAE](exercises/05_gae.py) | [Tests](tests/test_05_gae.py) [Solution](reference/05_gae.py) |
| <a name="ch-5"></a>[05 Multi-Step Returns and GAE](docs/en/part1-foundations/ch05_nstep_gae.md) | How does GAE trade bias for variance? | [5. GAE](exercises/05_gae.py) | [Tests](tests/test_05_gae.py) [Solution](reference/05_gae.py) |

<a name="post-training"></a>

### II · LLM post-training

How does the loss change when you have a demonstration, a preference pair, or a group of scored answers? Compare SFT, DPO and GRPO in exercises 6, 13 and 15.

| Chapter | Focus | PyTorch exercise | Check |
| :--- | :--- | :--- | :--- |
| <a name="ch-6"></a>[06 Mid-Training, SFT, and Evaluation](docs/en/part2-post-training/ch06_sft_midtraining.md) | Which tokens count toward loss? | [6. Masked SFT](exercises/06_masked_sft.py) | [Tests](tests/test_06_masked_sft.py) [Solution](reference/06_masked_sft.py) |
|  | | [7. SFT Step](exercises/07_sft_step.py) | [Tests](tests/test_07_sft_step.py) [Solution](reference/07_sft_step.py) |
|  | | [8. Pass@k and Maj@k](exercises/08_post_training_metrics.py) | [Tests](tests/test_08_post_training_metrics.py) [Solution](reference/08_post_training_metrics.py) |
| <a name="ch-7"></a>[07 PPO and KL Regularization](docs/en/part2-post-training/ch07_ppo.md) | What do clipping and KL constrain? | [9. PPO Clipping and Entropy](exercises/09_ppo.py) | [Tests](tests/test_09_ppo.py) [Solution](reference/09_ppo.py) |
|  | | [10. KL Estimates and Token Rewards](exercises/10_kl_estimators.py) | [Tests](tests/test_10_kl_estimators.py) [Solution](reference/10_kl_estimators.py) |
|  | | [11. PPO Step](exercises/11_ppo_step.py) | [Tests](tests/test_11_ppo_step.py) [Solution](reference/11_ppo_step.py) |
|  | | [12. KL Values and Gradients](exercises/12_kl_gradients.py) | [Tests](tests/test_12_kl_gradients.py) [Solution](reference/12_kl_gradients.py) |
| <a name="ch-8"></a>[08 Direct Preference Optimization (DPO)](docs/en/part2-post-training/ch08_dpo.md) | How do preferences enter the loss? | [13. DPO Loss](exercises/13_dpo.py) | [Tests](tests/test_13_dpo.py) [Solution](reference/13_dpo.py) |
|  | | [14. DPO Step](exercises/14_dpo_step.py) | [Tests](tests/test_14_dpo_step.py) [Solution](reference/14_dpo_step.py) |
| <a name="ch-9"></a>[09 GRPO and Group Baselines](docs/en/part2-post-training/ch09_grpo.md) | What if all scores tie? | [15. Group Advantage Estimation](exercises/15_grpo.py) | [Tests](tests/test_15_grpo.py) [Solution](reference/15_grpo.py) |
|  | | [16. GRPO Step](exercises/16_grpo_step.py) | [Tests](tests/test_16_grpo_step.py) [Solution](reference/16_grpo_step.py) |
|  | | [17. RLOO Step](exercises/17_rloo_step.py) | [Tests](tests/test_17_rloo_step.py) [Solution](reference/17_rloo_step.py) |
|  | | [18. REINFORCE++ Step](exercises/18_reinforce_pp_step.py) | [Tests](tests/test_18_reinforce_pp_step.py) [Solution](reference/18_reinforce_pp_step.py) |
|  | | [19. Group Sampling](exercises/19_group_sampling.py) | [Tests](tests/test_19_group_sampling.py) [Solution](reference/19_group_sampling.py) |
| <a name="ch-10"></a>[10 DAPO and Dr. GRPO](docs/en/part2-post-training/ch10_dapo_drgrpo.md) | Do longer answers get more weight? | [20. RLVR Variants](exercises/20_rlvr_variants.py) | [Tests](tests/test_20_rlvr_variants.py) [Solution](reference/20_rlvr_variants.py) |
|  | | [21. DAPO Step](exercises/21_dapo_step.py) | [Tests](tests/test_21_dapo_step.py) [Solution](reference/21_dapo_step.py) |
|  | | [22. Dr. GRPO Step](exercises/22_dr_grpo_step.py) | [Tests](tests/test_22_dr_grpo_step.py) [Solution](reference/22_dr_grpo_step.py) |
| <a name="ch-11"></a>[11 GSPO and Truncated Importance Sampling](docs/en/part2-post-training/ch11_gspo.md) | One ratio per sequence or token? | [Revisit 20: RLVR Variants](exercises/20_rlvr_variants.py) | [Tests](tests/test_20_rlvr_variants.py) [Solution](reference/20_rlvr_variants.py) |
|  | | [23. GSPO Step](exercises/23_gspo_step.py) | [Tests](tests/test_23_gspo_step.py) [Solution](reference/23_gspo_step.py) |
|  | | [Revisit 29: Truncated Importance Sampling](exercises/29_rollout_correction.py) | [Tests](tests/test_29_rollout_correction.py) [Solution](reference/29_rollout_correction.py) |
| <a name="ch-12"></a>[12 CISPO](docs/en/part2-post-training/ch12_cispo.md) | Does clipping weights stop gradients? | [Revisit 20: RLVR Variants](exercises/20_rlvr_variants.py) | [Tests](tests/test_20_rlvr_variants.py) [Solution](reference/20_rlvr_variants.py) |
|  | | [24. CISPO Step](exercises/24_cispo_step.py) | [Tests](tests/test_24_cispo_step.py) [Solution](reference/24_cispo_step.py) |
| <a name="ch-13"></a>[13 On-Policy Distillation (OPD)](docs/en/part2-post-training/ch13_opd.md) | Who samples the responses? | [25. Distillation and Credit Assignment](exercises/25_distillation.py) | [Tests](tests/test_25_distillation.py) [Solution](reference/25_distillation.py) |
|  | | [26. OPD Step](exercises/26_opd_step.py) | [Tests](tests/test_26_opd_step.py) [Solution](reference/26_opd_step.py) |
| <a name="ch-14"></a>[14 Multi-Teacher Distillation (MOPD)](docs/en/part2-post-training/ch14_mopd.md) | What if teachers disagree? | [Revisit 25: Distillation and Credit Assignment](exercises/25_distillation.py) | [Tests](tests/test_25_distillation.py) [Solution](reference/25_distillation.py) |
| <a name="ch-15"></a>[15 Data Curation and Curriculum Learning](docs/en/part2-post-training/ch15_data_curriculum.md) | Which prompts yield varied scores? | [Revisit 19: Group Sampling](exercises/19_group_sampling.py) | [Tests](tests/test_19_group_sampling.py) [Solution](reference/19_group_sampling.py) |
| <a name="ch-16"></a>[16 Reward Design and Verifiers](docs/en/part2-post-training/ch16_rewards_verifiers.md) | Does a high score imply correctness? | [27. Reward Models and Bias](exercises/27_reward_model.py) | [Tests](tests/test_27_reward_model.py) [Solution](reference/27_reward_model.py) |
|  | | [28. Reward Model Step](exercises/28_reward_model_step.py) | [Tests](tests/test_28_reward_model_step.py) [Solution](reference/28_reward_model_step.py) |
| <a name="ch-17"></a>[17 Rollout Engines and Async RL](docs/en/part2-post-training/ch17_rl_systems_infra.md) | How can we correct policy lag? | [29. Truncated Importance Sampling](exercises/29_rollout_correction.py) | [Tests](tests/test_29_rollout_correction.py) [Solution](reference/29_rollout_correction.py) |
|  | | [30. Policy Lag and Correction](exercises/30_off_policy.py) | [Tests](tests/test_30_off_policy.py) [Solution](reference/30_off_policy.py) |

<a name="agentic-rl"></a>

### III · Agentic RL

A tool call mixes model actions with environment output. Decide which tokens should receive gradients, then assign credit across turns.

| Chapter | Focus | PyTorch exercise | Check |
| :--- | :--- | :--- | :--- |
| <a name="ch-18"></a>[18 POMDPs and Observation Masking](docs/en/part3-agentic-rl/ch18_agentic_pomdp.md) | Should tool output enter the loss? | [31. Multi-Turn Rollouts and Masks](exercises/31_agentic_rollout.py) | [Tests](tests/test_31_agentic_rollout.py) [Solution](reference/31_agentic_rollout.py) |
| <a name="ch-19"></a>[19 Environments and Verifiable Tasks](docs/en/part3-agentic-rl/ch19_agentic_environments.md) | How do we verify success? | [32. Multi-Turn REINFORCE](exercises/32_agentic_step.py) | [Tests](tests/test_32_agentic_step.py) [Solution](reference/32_agentic_step.py) |
| <a name="ch-20"></a>[20 Self-Play and World Models](docs/en/part3-agentic-rl/ch20_agentic_selfplay_worldmodels.md) | Who simulates the next step? | Reading |  |
| <a name="ch-21"></a>[21 Cold Starts and Error Recovery](docs/en/part3-agentic-rl/ch21_agentic_coldstart.md) | Where does the first success come from? | [33. RFT and Success Replay](exercises/33_agentic_replay.py) | [Tests](tests/test_33_agentic_replay.py) [Solution](reference/33_agentic_replay.py) |
| <a name="ch-22"></a>[22 Multi-Turn Policy Optimization](docs/en/part3-agentic-rl/ch22_agentic_mt_grpo.md) | How should we weight unequal trajectories? | [34. Multi-Turn Objectives](exercises/34_agentic_objectives.py) | [Tests](tests/test_34_agentic_objectives.py) [Solution](reference/34_agentic_objectives.py) |
|  | | [35. Length Bias and Task Weights](exercises/35_agentic_diagnostics.py) | [Tests](tests/test_35_agentic_diagnostics.py) [Solution](reference/35_agentic_diagnostics.py) |
| <a name="ch-23"></a>[23 Step-Level Credit Assignment](docs/en/part3-agentic-rl/ch23_agentic_tree_gigpo.md) | How do we compare sibling branches? | [36. Tree-GRPO and GiGPO](exercises/36_agentic_credit.py) | [Tests](tests/test_36_agentic_credit.py) [Solution](reference/36_agentic_credit.py) |
| <a name="ch-24"></a>[24 Turn-Level Value Estimation](docs/en/part3-agentic-rl/ch24_agentic_vapo_vineppo.md) | How much is a turn worth? | [37. Turn-Level GAE and Branch Values](exercises/37_agentic_values.py) | [Tests](tests/test_37_agentic_values.py) [Solution](reference/37_agentic_values.py) |
| <a name="ch-25"></a>[25 Replaying Rare Successes](docs/en/part3-agentic-rl/ch25_agentic_replay_hybrid.md) | When should we replay a success? | [Revisit 33: RFT and Success Replay](exercises/33_agentic_replay.py) | [Tests](tests/test_33_agentic_replay.py) [Solution](reference/33_agentic_replay.py) |
| <a name="ch-26"></a>[26 Context Management and Test-Time Scaling](docs/en/part3-agentic-rl/ch26_agentic_context_scaling.md) | Which history fits the budget? | Reading |  |

<a name="rsi"></a>

### IV · Recursive self-improvement

Did the model learn, or did it just get more attempts? Distill verified answers, turn off search, and compare held-out Pass@1 before and after the update.

| Chapter | Focus | PyTorch exercise | Check |
| :--- | :--- | :--- | :--- |
| <a name="ch-27"></a>[27 Outer-Loop Policy Iteration](docs/en/part4-rsi/ch27_rsi_rl_foundations.md) | What carries over between iterations? | [Revisit 38: Search, Verify, and Distill](exercises/38_search_distill.py) | [Tests](tests/test_38_search_distill.py) [Solution](reference/38_search_distill.py) |
| <a name="ch-28"></a>[28 Search, Distillation, and Self-Evolution](docs/en/part4-rsi/ch28_rsi_search_distill_evolution.md) | How can search teach the policy? | [38. Search, Verify, and Distill](exercises/38_search_distill.py) | [Tests](tests/test_38_search_distill.py) [Solution](reference/38_search_distill.py) |
| <a name="ch-29"></a>[29 Model Collapse and Independent Evaluation](docs/en/part4-rsi/ch29_rsi_grounding_limits.md) | How do we verify gains independently? | [Revisit 38: Search, Verify, and Distill](exercises/38_search_distill.py) | [Tests](tests/test_38_search_distill.py) [Solution](reference/38_search_distill.py) |

<a name="appendix"></a>

### Appendix · Theory

| Chapter | Focus | PyTorch exercise | Check |
| :--- | :--- | :--- | :--- |
| <a name="ch-a"></a>[Appendix A Objectives, Gradients, and KL](docs/en/appendix/appendix_a_theoretical_synthesis.md) | Equal values, equal gradients? | [Revisit 12: KL Values and Gradients](exercises/12_kl_gradients.py) | [Tests](tests/test_12_kl_gradients.py) [Solution](reference/12_kl_gradients.py) |

## Repository layout

```text
docs/          Bilingual tutorials (zh/ and en/, 29 chapters + Appendix A)
exercises/     38 bilingual from-scratch PyTorch exercises
reference/     38 commented worked solutions
examples/      4 CPU-only walkthrough demo scripts
tests/         Unit tests and repository contract checks
run-test       Single-exercise and full-suite CPU test runner
ALGORITHMS.md  Papers and implementation notes
```

## Contributing

Found a mistake in a derivation, implementation or translation? [Open an issue](https://github.com/Zhoujun-Ye/hello-post-training/issues/new) with the chapter or exercise number, what you expected and what you observed. A small test that exposes a missing edge case is especially helpful.

[Papers and implementation notes](ALGORITHMS.md) · [Back to curriculum](#curriculum)
