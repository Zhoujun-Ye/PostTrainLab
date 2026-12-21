<div align="center">

<img src="assets/posttrainlab.svg" width="100%" alt="PostTrainLab · LLM Post-Training &amp; Agentic RL">

### LLM Post-Training: From Policy Gradients to Agentic RL

**[Read the Book](book/PostTrainLab.pdf)** · **[Download PDF](https://raw.githubusercontent.com/Zhoujun-Ye/PostTrainLab/main/book/PostTrainLab.pdf)** · [Curriculum](#curriculum) · [Run Tests](#run-tests)

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white&labelColor=19333D)
![PyTorch 2.7.1](https://img.shields.io/badge/PyTorch-2.7.1-D54B30?style=flat-square&logo=pytorch&logoColor=white&labelColor=19333D)
![CPU only](https://img.shields.io/badge/CPU-only-087F70?style=flat-square&labelColor=19333D)

</div>

**PostTrainLab** pairs a textbook on LLM post-training with **38 PyTorch exercises**. Read a chapter, implement the algorithm, then check your work against the tests and reference solutions. All exercises run on a CPU without downloading model weights or datasets.

<a name="curriculum"></a>

## Chapters and Exercises

[Algorithm sources and implementation notes](ALGORITHMS.md)

Chapter numbers follow the PDF. Chapter titles link to the LaTeX source. Choose an exercise to open its Python file, or use the matching number to view the solution or tests. “See” marks exercises shared across chapters.

| Ch. | Theory | PyTorch Exercises | Solutions | Tests |
| :---: | :--- | :--- | :---: | :---: |
| | **I · RL Foundations** | | | |
| <a name="ch-1"></a>01 | [RL Fundamentals](book/chapters/01_fundamentals.tex) |   |   |   |
| <a name="ch-2"></a>02 | [Bellman Equations](book/chapters/02_bellman.tex) |   |   |   |
| <a name="ch-3"></a>03 | [Policy Gradients and Baselines](book/chapters/03_policy_gradient_baselines.tex) | [1. Discounted Returns](exercises/01_returns.py)<br>[2. Response Log Probabilities](exercises/02_response_log_probs.py)<br>[3. REINFORCE and Baselines](exercises/03_reinforce.py)<br>[4. REINFORCE Step](exercises/04_reinforce_step.py) | [01](reference/01_returns.py)<br>[02](reference/02_response_log_probs.py)<br>[03](reference/03_reinforce.py)<br>[04](reference/04_reinforce_step.py) | [01](tests/test_01_returns.py)<br>[02](tests/test_02_response_log_probs.py)<br>[03](tests/test_03_reinforce.py)<br>[04](tests/test_04_reinforce_step.py) |
| <a name="ch-4"></a>04 | [Value Functions, TD, and Actor-Critic](book/chapters/04_value_td_actor_critic.tex) | [See 5: GAE](exercises/05_gae.py) | [05](reference/05_gae.py) | [05](tests/test_05_gae.py) |
| <a name="ch-5"></a>05 | [Multi-Step Returns and GAE](book/chapters/05_nstep_gae.tex) | [5. GAE](exercises/05_gae.py) | [05](reference/05_gae.py) | [05](tests/test_05_gae.py) |
| | **II · LLM Post-Training** | | | |
| <a name="ch-6"></a>06 | [Mid-Training, SFT, and Evaluation](book/chapters/05b_sft_midtraining.tex) | [6. Masked SFT](exercises/06_masked_sft.py)<br>[7. SFT Step](exercises/07_sft_step.py)<br>[8. Pass@k and Maj@k](exercises/08_post_training_metrics.py) | [06](reference/06_masked_sft.py)<br>[07](reference/07_sft_step.py)<br>[08](reference/08_post_training_metrics.py) | [06](tests/test_06_masked_sft.py)<br>[07](tests/test_07_sft_step.py)<br>[08](tests/test_08_post_training_metrics.py) |
| <a name="ch-7"></a>07 | [PPO and KL Regularization](book/chapters/06_ppo.tex) | [9. PPO Clipping and Entropy](exercises/09_ppo.py)<br>[10. KL Estimates and Token Rewards](exercises/10_kl_estimators.py)<br>[11. PPO Step](exercises/11_ppo_step.py)<br>[12. KL Values and Gradients](exercises/12_kl_gradients.py) | [09](reference/09_ppo.py)<br>[10](reference/10_kl_estimators.py)<br>[11](reference/11_ppo_step.py)<br>[12](reference/12_kl_gradients.py) | [09](tests/test_09_ppo.py)<br>[10](tests/test_10_kl_estimators.py)<br>[11](tests/test_11_ppo_step.py)<br>[12](tests/test_12_kl_gradients.py) |
| <a name="ch-8"></a>08 | [Direct Preference Optimization](book/chapters/07_dpo.tex) | [13. DPO Loss](exercises/13_dpo.py)<br>[14. DPO Step](exercises/14_dpo_step.py) | [13](reference/13_dpo.py)<br>[14](reference/14_dpo_step.py) | [13](tests/test_13_dpo.py)<br>[14](tests/test_14_dpo_step.py) |
| <a name="ch-9"></a>09 | [GRPO and Group Baselines](book/chapters/08_grpo.tex) | [15. Group Advantage Estimation](exercises/15_grpo.py)<br>[16. GRPO Step](exercises/16_grpo_step.py)<br>[17. RLOO Step](exercises/17_rloo_step.py)<br>[18. REINFORCE++ Step](exercises/18_reinforce_pp_step.py)<br>[19. Group Sampling](exercises/19_group_sampling.py) | [15](reference/15_grpo.py)<br>[16](reference/16_grpo_step.py)<br>[17](reference/17_rloo_step.py)<br>[18](reference/18_reinforce_pp_step.py)<br>[19](reference/19_group_sampling.py) | [15](tests/test_15_grpo.py)<br>[16](tests/test_16_grpo_step.py)<br>[17](tests/test_17_rloo_step.py)<br>[18](tests/test_18_reinforce_pp_step.py)<br>[19](tests/test_19_group_sampling.py) |
| <a name="ch-10"></a>10 | [DAPO and Dr. GRPO](book/chapters/10_dapo_drgrpo.tex) | [20. RLVR Variants](exercises/20_rlvr_variants.py)<br>[21. DAPO Step](exercises/21_dapo_step.py)<br>[22. Dr. GRPO Step](exercises/22_dr_grpo_step.py) | [20](reference/20_rlvr_variants.py)<br>[21](reference/21_dapo_step.py)<br>[22](reference/22_dr_grpo_step.py) | [20](tests/test_20_rlvr_variants.py)<br>[21](tests/test_21_dapo_step.py)<br>[22](tests/test_22_dr_grpo_step.py) |
| <a name="ch-11"></a>11 | [GSPO and Truncated Importance Sampling](book/chapters/11_gspo.tex) | [See 20: RLVR Variants](exercises/20_rlvr_variants.py)<br>[23. GSPO Step](exercises/23_gspo_step.py)<br>[See 29: Truncated Importance Sampling](exercises/29_rollout_correction.py) | [20](reference/20_rlvr_variants.py)<br>[23](reference/23_gspo_step.py)<br>[29](reference/29_rollout_correction.py) | [20](tests/test_20_rlvr_variants.py)<br>[23](tests/test_23_gspo_step.py)<br>[29](tests/test_29_rollout_correction.py) |
| <a name="ch-12"></a>12 | [CISPO](book/chapters/12_cispo.tex) | [See 20: RLVR Variants](exercises/20_rlvr_variants.py)<br>[24. CISPO Step](exercises/24_cispo_step.py) | [20](reference/20_rlvr_variants.py)<br>[24](reference/24_cispo_step.py) | [20](tests/test_20_rlvr_variants.py)<br>[24](tests/test_24_cispo_step.py) |
| <a name="ch-13"></a>13 | [On-Policy Distillation](book/chapters/13_opd.tex) | [25. Distillation and Credit Assignment](exercises/25_distillation.py)<br>[26. OPD Step](exercises/26_opd_step.py) | [25](reference/25_distillation.py)<br>[26](reference/26_opd_step.py) | [25](tests/test_25_distillation.py)<br>[26](tests/test_26_opd_step.py) |
| <a name="ch-14"></a>14 | [Multi-Teacher Distillation](book/chapters/14_mopd.tex) | [See 25: Distillation and Credit Assignment](exercises/25_distillation.py) | [25](reference/25_distillation.py) | [25](tests/test_25_distillation.py) |
| <a name="ch-15"></a>15 | [Data Curation and Curriculum Learning](book/chapters/15_llm_data_curriculum.tex) | [See 19: Group Sampling](exercises/19_group_sampling.py) | [19](reference/19_group_sampling.py) | [19](tests/test_19_group_sampling.py) |
| <a name="ch-16"></a>16 | [Reward Design and Verifiers](book/chapters/16_llm_rewards_verifiers.tex) | [27. Reward Models and Bias](exercises/27_reward_model.py)<br>[28. Reward Model Step](exercises/28_reward_model_step.py) | [27](reference/27_reward_model.py)<br>[28](reference/28_reward_model_step.py) | [27](tests/test_27_reward_model.py)<br>[28](tests/test_28_reward_model_step.py) |
| <a name="ch-17"></a>17 | [Rollout Engines and Async RL](book/chapters/16b_rl_systems_infra.tex) | [29. Truncated Importance Sampling](exercises/29_rollout_correction.py)<br>[30. Policy Lag and Correction](exercises/30_off_policy.py) | [29](reference/29_rollout_correction.py)<br>[30](reference/30_off_policy.py) | [29](tests/test_29_rollout_correction.py)<br>[30](tests/test_30_off_policy.py) |
| | **III · Agentic RL** | | | |
| <a name="ch-18"></a>18 | [POMDPs and Observation Masking](book/chapters/17_agentic_pomdp.tex) | [31. Multi-Turn Rollouts and Masks](exercises/31_agentic_rollout.py) | [31](reference/31_agentic_rollout.py) | [31](tests/test_31_agentic_rollout.py) |
| <a name="ch-19"></a>19 | [Environments and Verifiable Tasks](book/chapters/18_agentic_environments.tex) | [32. Multi-Turn REINFORCE](exercises/32_agentic_step.py) | [32](reference/32_agentic_step.py) | [32](tests/test_32_agentic_step.py) |
| <a name="ch-20"></a>20 | [Self-Play and World Models](book/chapters/19_agentic_selfplay_worldmodels.tex) |   |   |   |
| <a name="ch-21"></a>21 | [Cold Starts and Error Recovery](book/chapters/20_agentic_coldstart.tex) | [33. RFT and Success Replay](exercises/33_agentic_replay.py) | [33](reference/33_agentic_replay.py) | [33](tests/test_33_agentic_replay.py) |
| <a name="ch-22"></a>22 | [Multi-Turn Policy Optimization](book/chapters/21_agentic_mt_grpo.tex) | [34. Multi-Turn Objectives](exercises/34_agentic_objectives.py)<br>[35. Length Bias and Task Weights](exercises/35_agentic_diagnostics.py) | [34](reference/34_agentic_objectives.py)<br>[35](reference/35_agentic_diagnostics.py) | [34](tests/test_34_agentic_objectives.py)<br>[35](tests/test_35_agentic_diagnostics.py) |
| <a name="ch-23"></a>23 | [Step-Level Credit Assignment](book/chapters/22_agentic_tree_gigpo.tex) | [36. Tree-GRPO and GiGPO](exercises/36_agentic_credit.py) | [36](reference/36_agentic_credit.py) | [36](tests/test_36_agentic_credit.py) |
| <a name="ch-24"></a>24 | [Turn-Level Value Estimation](book/chapters/23_agentic_vapo_vineppo.tex) | [37. Turn-Level GAE and Branch Values](exercises/37_agentic_values.py) | [37](reference/37_agentic_values.py) | [37](tests/test_37_agentic_values.py) |
| <a name="ch-25"></a>25 | [Replaying Rare Successes](book/chapters/25_agentic_replay_hybrid.tex) | [See 33: RFT and Success Replay](exercises/33_agentic_replay.py) | [33](reference/33_agentic_replay.py) | [33](tests/test_33_agentic_replay.py) |
| <a name="ch-26"></a>26 | [Context Management and Test-Time Scaling](book/chapters/26_agentic_context_scaling.tex) |   |   |   |
| | **IV · Recursive Self-Improvement** | | | |
| <a name="ch-27"></a>27 | [Outer-Loop Policy Iteration](book/chapters/28_rsi_rl_foundations.tex) | [See 38: Search, Verify, and Distill](exercises/38_search_distill.py) | [38](reference/38_search_distill.py) | [38](tests/test_38_search_distill.py) |
| <a name="ch-28"></a>28 | [Search, Distillation, and Self-Evolution](book/chapters/29_rsi_search_distill_evolution.tex) | [38. Search, Verify, and Distill](exercises/38_search_distill.py) | [38](reference/38_search_distill.py) | [38](tests/test_38_search_distill.py) |
| <a name="ch-29"></a>29 | [Model Collapse and Independent Evaluation](book/chapters/30_rsi_grounding_limits.tex) | [See 38: Search, Verify, and Distill](exercises/38_search_distill.py) | [38](reference/38_search_distill.py) | [38](tests/test_38_search_distill.py) |
| | **Appendix** | | | |
| <a name="ch-a"></a>A | [Objectives, Gradients, and KL](book/chapters/31_interview_research_guide.tex) | [See 12: KL Values and Gradients](exercises/12_kl_gradients.py) | [12](reference/12_kl_gradients.py) | [12](tests/test_12_kl_gradients.py) |

## Run Tests

From the repository root, use [uv](https://docs.astral.sh/uv/) to set up the local environment:

```bash
uv sync --python 3.11
bash run-test 2                                # Test your solution to exercise 2
POSTTRAINLAB_TARGET=reference bash run-test 2  # Test the reference solution
```

Omit the exercise number to run the full suite. In VS Code, save the current exercise and press `Cmd+Shift+B` (macOS) or `Ctrl+Shift+B` (Windows/Linux) to run its tests.

To keep your solutions out of Git, run `cp -R exercises personal` once on a fresh clone. Work in `personal/` and run `POSTTRAINLAB_TARGET=personal bash run-test 2`, or use the same VS Code shortcut.

[Build the Book](book/README.md#build) · [Back to Curriculum](#curriculum)
