# Hello Post-Training · English Tutorial

[Course home](../../README_EN.md) · [中文教程](../zh/README.md) · [Quick start](../../README_EN.md#run-tests)

The chapters match the companion textbook one for one. Exercise numbers are separate: chapter 03 covers exercises 1 to 4. For each equation, identify who samples, which positions count toward the loss and which parameters receive gradients. Work through a tiny example before checking the tests.

## Notation

| Symbol | Meaning |
| :--- | :--- |
| $\mathcal{S}, \mathcal{A}, \mathcal{O}$ | State, action and observation spaces |
| $\tau, H$ | Trajectory and horizon |
| $\pi_{\theta}, \pi_{\theta_{\mathrm{old}}}$ | Current policy and pre-update snapshot |
| $\pi_{\beta}, \pi_{\mathrm{ref}}$ | Behavior policy that sampled the data and reference policy for KL regularization |
| $G_t, \delta_t$ | Return from time t and one-step TD error |
| $V^\pi(s), Q^\pi(s,a)$ | State value and action value |
| $A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s)$ | Advantage relative to the state baseline |
| $r_t(\theta)$ | PPO probability ratio for the same action under the current and old policies |
| $D_{\mathrm{KL}}(p \parallel q)$ | KL divergence from p to q, with expectation under p |
| $\operatorname{sg}[x]$ | Keep the value but stop the gradient, as in `x.detach()` |

## Study tracks

- **A · Full course:** Read chapters 01 to 29 in order, work through all 38 exercises, then revisit gradients in Appendix A.
- **B · Interviews and RLVR:** Read 03, 05 and 07 to 12. Use exercises 12, 15 and 20 to explain KL, group baselines and clipping.
- **C · Agentic RL:** Start with group comparisons in 09, then read 18 to 26. Trace rewards back to individual actions in exercises 31 to 37.

## Chapters and exercises

All 29 chapters and Appendix A are ready to read, accompanied by [4 CPU-only walkthrough demos](../../examples/README.md). “Revisit” marks a different use of an existing exercise.

| Chapter | PyTorch exercises |
| :--- | :--- |
| [01 RL Fundamentals](part1-foundations/ch01_fundamentals.md) | Reading |
| [02 Bellman Equations](part1-foundations/ch02_bellman.md) | Reading |
| [03 Policy Gradients and Baselines](part1-foundations/ch03_policy_gradient_baselines.md) | [1](../../exercises/01_returns.py) · [2](../../exercises/02_response_log_probs.py) · [3](../../exercises/03_reinforce.py) · [4](../../exercises/04_reinforce_step.py) |
| [04 Value Functions, TD, and Actor-Critic](part1-foundations/ch04_value_td_actor_critic.md) | [Revisit 5](../../exercises/05_gae.py) |
| [05 Multi-Step Returns and GAE](part1-foundations/ch05_nstep_gae.md) | [5](../../exercises/05_gae.py) |
| [06 Mid-Training, SFT, and Evaluation](part2-post-training/ch06_sft_midtraining.md) | [6](../../exercises/06_masked_sft.py) · [7](../../exercises/07_sft_step.py) · [8](../../exercises/08_post_training_metrics.py) |
| [07 PPO and KL Regularization](part2-post-training/ch07_ppo.md) | [9](../../exercises/09_ppo.py) · [10](../../exercises/10_kl_estimators.py) · [11](../../exercises/11_ppo_step.py) · [12](../../exercises/12_kl_gradients.py) |
| [08 Direct Preference Optimization (DPO)](part2-post-training/ch08_dpo.md) | [13](../../exercises/13_dpo.py) · [14](../../exercises/14_dpo_step.py) |
| [09 GRPO and Group Baselines](part2-post-training/ch09_grpo.md) | [15](../../exercises/15_grpo.py) · [16](../../exercises/16_grpo_step.py) · [17](../../exercises/17_rloo_step.py) · [18](../../exercises/18_reinforce_pp_step.py) · [19](../../exercises/19_group_sampling.py) |
| [10 DAPO and Dr. GRPO](part2-post-training/ch10_dapo_drgrpo.md) | [20](../../exercises/20_rlvr_variants.py) · [21](../../exercises/21_dapo_step.py) · [22](../../exercises/22_dr_grpo_step.py) |
| [11 GSPO and Truncated Importance Sampling](part2-post-training/ch11_gspo.md) | [Revisit 20](../../exercises/20_rlvr_variants.py) · [23](../../exercises/23_gspo_step.py) · [Revisit 29](../../exercises/29_rollout_correction.py) |
| [12 CISPO](part2-post-training/ch12_cispo.md) | [Revisit 20](../../exercises/20_rlvr_variants.py) · [24](../../exercises/24_cispo_step.py) |
| [13 On-Policy Distillation (OPD)](part2-post-training/ch13_opd.md) | [25](../../exercises/25_distillation.py) · [26](../../exercises/26_opd_step.py) |
| [14 Multi-Teacher Distillation (MOPD)](part2-post-training/ch14_mopd.md) | [Revisit 25](../../exercises/25_distillation.py) |
| [15 Data Curation and Curriculum Learning](part2-post-training/ch15_data_curriculum.md) | [Revisit 19](../../exercises/19_group_sampling.py) |
| [16 Reward Design and Verifiers](part2-post-training/ch16_rewards_verifiers.md) | [27](../../exercises/27_reward_model.py) · [28](../../exercises/28_reward_model_step.py) |
| [17 Rollout Engines and Async RL](part2-post-training/ch17_rl_systems_infra.md) | [29](../../exercises/29_rollout_correction.py) · [30](../../exercises/30_off_policy.py) |
| [18 POMDPs and Observation Masking](part3-agentic-rl/ch18_agentic_pomdp.md) | [31](../../exercises/31_agentic_rollout.py) |
| [19 Environments and Verifiable Tasks](part3-agentic-rl/ch19_agentic_environments.md) | [32](../../exercises/32_agentic_step.py) |
| [20 Self-Play and World Models](part3-agentic-rl/ch20_agentic_selfplay_worldmodels.md) | Reading |
| [21 Cold Starts and Error Recovery](part3-agentic-rl/ch21_agentic_coldstart.md) | [33](../../exercises/33_agentic_replay.py) |
| [22 Multi-Turn Policy Optimization](part3-agentic-rl/ch22_agentic_mt_grpo.md) | [34](../../exercises/34_agentic_objectives.py) · [35](../../exercises/35_agentic_diagnostics.py) |
| [23 Step-Level Credit Assignment](part3-agentic-rl/ch23_agentic_tree_gigpo.md) | [36](../../exercises/36_agentic_credit.py) |
| [24 Turn-Level Value Estimation](part3-agentic-rl/ch24_agentic_vapo_vineppo.md) | [37](../../exercises/37_agentic_values.py) |
| [25 Replaying Rare Successes](part3-agentic-rl/ch25_agentic_replay_hybrid.md) | [Revisit 33](../../exercises/33_agentic_replay.py) |
| [26 Context Management and Test-Time Scaling](part3-agentic-rl/ch26_agentic_context_scaling.md) | Reading |
| [27 Outer-Loop Policy Iteration](part4-rsi/ch27_rsi_rl_foundations.md) | [Revisit 38](../../exercises/38_search_distill.py) |
| [28 Search, Distillation, and Self-Evolution](part4-rsi/ch28_rsi_search_distill_evolution.md) | [38](../../exercises/38_search_distill.py) |
| [29 Model Collapse and Independent Evaluation](part4-rsi/ch29_rsi_grounding_limits.md) | [Revisit 38](../../exercises/38_search_distill.py) |
| [Appendix A Objectives, Gradients, and KL](appendix/appendix_a_theoretical_synthesis.md) | [Revisit 12](../../exercises/12_kl_gradients.py) |
