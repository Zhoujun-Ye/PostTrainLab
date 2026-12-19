<div align="center">

<img src="assets/posttrainlab.svg" width="100%" alt="PostTrainLab · LLM Post-Training &amp; Agentic RL">

### 大模型后训练：从策略梯度到智能体强化学习

**[在线阅读](book/PostTrainLab.pdf)**　·　**[下载英文教材](https://raw.githubusercontent.com/Zhoujun-Ye/PostTrainLab/main/book/PostTrainLab.pdf)**　·　[章节与练习](#curriculum)　·　[运行测试](#运行测试)

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white&labelColor=19333D)
![PyTorch 2.7.1](https://img.shields.io/badge/PyTorch-2.7.1-D54B30?style=flat-square&logo=pytorch&logoColor=white&labelColor=19333D)
![CPU only](https://img.shields.io/badge/CPU-only-087F70?style=flat-square&labelColor=19333D)

</div>

**PostTrainLab** 将一本英文教材与 38 道 PyTorch 练习配在一起。读完一章，就能在 CPU 上实现对应算法、运行测试并对照参考代码，无需下载模型权重或数据集。

<a name="curriculum"></a>

## 章节与练习

按 PDF 章号排列。点击章节查看 LaTeX 源码，点击题名打开练习，右侧数字链接到同题的参考实现和测试。标注「关联」的练习由多章共用。

| 章 | 理论 | PyTorch 练习 | 参考 | 测试 |
| :---: | :--- | :--- | :---: | :---: |
| | **I · 强化学习基础** | | | |
| <a name="ch-1"></a>01 | [强化学习基础](book/chapters/01_fundamentals.tex) |   |   |   |
| <a name="ch-2"></a>02 | [Bellman 方程](book/chapters/02_bellman.tex) |   |   |   |
| <a name="ch-3"></a>03 | [策略梯度与基线](book/chapters/03_policy_gradient_baselines.tex) | [1. 折扣回报](exercises/01_returns.py)<br>[2. 回答的 log-prob](exercises/02_response_log_probs.py)<br>[3. REINFORCE 与基线](exercises/03_reinforce.py)<br>[4. REINFORCE 迭代](exercises/04_reinforce_step.py) | [01](reference/01_returns.py)<br>[02](reference/02_response_log_probs.py)<br>[03](reference/03_reinforce.py)<br>[04](reference/04_reinforce_step.py) | [01](tests/test_01_returns.py)<br>[02](tests/test_02_response_log_probs.py)<br>[03](tests/test_03_reinforce.py)<br>[04](tests/test_04_reinforce_step.py) |
| <a name="ch-4"></a>04 | [价值函数、TD 与 Actor-Critic](book/chapters/04_value_td_actor_critic.tex) | [关联 5 GAE](exercises/05_gae.py) | [05](reference/05_gae.py) | [05](tests/test_05_gae.py) |
| <a name="ch-5"></a>05 | [多步回报与 GAE](book/chapters/05_nstep_gae.tex) | [5. GAE](exercises/05_gae.py) | [05](reference/05_gae.py) | [05](tests/test_05_gae.py) |
| | **II · 大模型后训练** | | | |
| <a name="ch-6"></a>06 | [Mid-Training、SFT 与评估](book/chapters/05b_sft_midtraining.tex) | [6. Masked SFT](exercises/06_masked_sft.py)<br>[7. SFT 迭代](exercises/07_sft_step.py)<br>[8. Pass@k 与 Maj@k](exercises/08_post_training_metrics.py) | [06](reference/06_masked_sft.py)<br>[07](reference/07_sft_step.py)<br>[08](reference/08_post_training_metrics.py) | [06](tests/test_06_masked_sft.py)<br>[07](tests/test_07_sft_step.py)<br>[08](tests/test_08_post_training_metrics.py) |
| <a name="ch-7"></a>07 | [PPO 与 KL 正则化](book/chapters/06_ppo.tex) | [9. PPO 裁剪与熵](exercises/09_ppo.py)<br>[10. KL 估计与 token 奖励](exercises/10_kl_estimators.py)<br>[11. PPO 迭代](exercises/11_ppo_step.py)<br>[12. KL 数值与梯度](exercises/12_kl_gradients.py) | [09](reference/09_ppo.py)<br>[10](reference/10_kl_estimators.py)<br>[11](reference/11_ppo_step.py)<br>[12](reference/12_kl_gradients.py) | [09](tests/test_09_ppo.py)<br>[10](tests/test_10_kl_estimators.py)<br>[11](tests/test_11_ppo_step.py)<br>[12](tests/test_12_kl_gradients.py) |
| <a name="ch-8"></a>08 | [DPO 偏好优化](book/chapters/07_dpo.tex) | [13. DPO 损失](exercises/13_dpo.py)<br>[14. DPO 迭代](exercises/14_dpo_step.py) | [13](reference/13_dpo.py)<br>[14](reference/14_dpo_step.py) | [13](tests/test_13_dpo.py)<br>[14](tests/test_14_dpo_step.py) |
| <a name="ch-9"></a>09 | [GRPO 与组内基线](book/chapters/08_grpo.tex) | [15. 组内优势估计](exercises/15_grpo.py)<br>[16. GRPO 迭代](exercises/16_grpo_step.py)<br>[17. RLOO 迭代](exercises/17_rloo_step.py)<br>[18. REINFORCE++ 迭代](exercises/18_reinforce_pp_step.py)<br>[19. 分组采样](exercises/19_group_sampling.py) | [15](reference/15_grpo.py)<br>[16](reference/16_grpo_step.py)<br>[17](reference/17_rloo_step.py)<br>[18](reference/18_reinforce_pp_step.py)<br>[19](reference/19_group_sampling.py) | [15](tests/test_15_grpo.py)<br>[16](tests/test_16_grpo_step.py)<br>[17](tests/test_17_rloo_step.py)<br>[18](tests/test_18_reinforce_pp_step.py)<br>[19](tests/test_19_group_sampling.py) |
| <a name="ch-10"></a>10 | [DAPO 与 Dr. GRPO](book/chapters/10_dapo_drgrpo.tex) | [20. RLVR 变体](exercises/20_rlvr_variants.py)<br>[21. DAPO 迭代](exercises/21_dapo_step.py)<br>[22. Dr. GRPO 迭代](exercises/22_dr_grpo_step.py) | [20](reference/20_rlvr_variants.py)<br>[21](reference/21_dapo_step.py)<br>[22](reference/22_dr_grpo_step.py) | [20](tests/test_20_rlvr_variants.py)<br>[21](tests/test_21_dapo_step.py)<br>[22](tests/test_22_dr_grpo_step.py) |
| <a name="ch-11"></a>11 | [GSPO 与截断重要性采样](book/chapters/11_gspo.tex) | [关联 20 RLVR 变体](exercises/20_rlvr_variants.py)<br>[23. GSPO 迭代](exercises/23_gspo_step.py)<br>[关联 29 TIS](exercises/29_rollout_correction.py) | [20](reference/20_rlvr_variants.py)<br>[23](reference/23_gspo_step.py)<br>[29](reference/29_rollout_correction.py) | [20](tests/test_20_rlvr_variants.py)<br>[23](tests/test_23_gspo_step.py)<br>[29](tests/test_29_rollout_correction.py) |
| <a name="ch-12"></a>12 | [CISPO](book/chapters/12_cispo.tex) | [关联 20 RLVR 变体](exercises/20_rlvr_variants.py)<br>[24. CISPO 迭代](exercises/24_cispo_step.py) | [20](reference/20_rlvr_variants.py)<br>[24](reference/24_cispo_step.py) | [20](tests/test_20_rlvr_variants.py)<br>[24](tests/test_24_cispo_step.py) |
| <a name="ch-13"></a>13 | [在线策略蒸馏 OPD](book/chapters/13_opd.tex) | [25. 蒸馏与信用分配](exercises/25_distillation.py)<br>[26. OPD 迭代](exercises/26_opd_step.py) | [25](reference/25_distillation.py)<br>[26](reference/26_opd_step.py) | [25](tests/test_25_distillation.py)<br>[26](tests/test_26_opd_step.py) |
| <a name="ch-14"></a>14 | [多教师蒸馏 MOPD](book/chapters/14_mopd.tex) | [关联 25 蒸馏与信用分配](exercises/25_distillation.py) | [25](reference/25_distillation.py) | [25](tests/test_25_distillation.py) |
| <a name="ch-15"></a>15 | [数据筛选与课程学习](book/chapters/15_llm_data_curriculum.tex) | [关联 19 分组采样](exercises/19_group_sampling.py) | [19](reference/19_group_sampling.py) | [19](tests/test_19_group_sampling.py) |
| <a name="ch-16"></a>16 | [奖励设计与验证器](book/chapters/16_llm_rewards_verifiers.tex) | [27. 奖励模型与偏差](exercises/27_reward_model.py)<br>[28. 奖励模型迭代](exercises/28_reward_model_step.py) | [27](reference/27_reward_model.py)<br>[28](reference/28_reward_model_step.py) | [27](tests/test_27_reward_model.py)<br>[28](tests/test_28_reward_model_step.py) |
| <a name="ch-17"></a>17 | [采样引擎与异步训练](book/chapters/16b_rl_systems_infra.tex) | [29. TIS](exercises/29_rollout_correction.py)<br>[30. 策略滞后与校正](exercises/30_off_policy.py) | [29](reference/29_rollout_correction.py)<br>[30](reference/30_off_policy.py) | [29](tests/test_29_rollout_correction.py)<br>[30](tests/test_30_off_policy.py) |
| | **III · 智能体强化学习** | | | |
| <a name="ch-18"></a>18 | [POMDP 与观察掩码](book/chapters/17_agentic_pomdp.tex) | [31. 多轮采样与掩码](exercises/31_agentic_rollout.py) | [31](reference/31_agentic_rollout.py) | [31](tests/test_31_agentic_rollout.py) |
| <a name="ch-19"></a>19 | [交互环境与可验证任务](book/chapters/18_agentic_environments.tex) | [32. 多轮 REINFORCE](exercises/32_agentic_step.py) | [32](reference/32_agentic_step.py) | [32](tests/test_32_agentic_step.py) |
| <a name="ch-20"></a>20 | [自博弈与世界模型](book/chapters/19_agentic_selfplay_worldmodels.tex) |   |   |   |
| <a name="ch-21"></a>21 | [冷启动与错误恢复](book/chapters/20_agentic_coldstart.tex) | [33. RFT 与成功回放](exercises/33_agentic_replay.py) | [33](reference/33_agentic_replay.py) | [33](tests/test_33_agentic_replay.py) |
| <a name="ch-22"></a>22 | [多轮策略优化](book/chapters/21_agentic_mt_grpo.tex) | [34. 多轮目标函数](exercises/34_agentic_objectives.py)<br>[35. 长度偏置与任务权重](exercises/35_agentic_diagnostics.py) | [34](reference/34_agentic_objectives.py)<br>[35](reference/35_agentic_diagnostics.py) | [34](tests/test_34_agentic_objectives.py)<br>[35](tests/test_35_agentic_diagnostics.py) |
| <a name="ch-23"></a>23 | [步骤级信用分配](book/chapters/22_agentic_tree_gigpo.tex) | [36. Tree-GRPO 与 GiGPO](exercises/36_agentic_credit.py) | [36](reference/36_agentic_credit.py) | [36](tests/test_36_agentic_credit.py) |
| <a name="ch-24"></a>24 | [回合级价值估计](book/chapters/23_agentic_vapo_vineppo.tex) | [37. Turn GAE 与分支价值](exercises/37_agentic_values.py) | [37](reference/37_agentic_values.py) | [37](tests/test_37_agentic_values.py) |
| <a name="ch-25"></a>25 | [稀有成功轨迹与回放](book/chapters/25_agentic_replay_hybrid.tex) | [关联 33 RFT 与成功回放](exercises/33_agentic_replay.py) | [33](reference/33_agentic_replay.py) | [33](tests/test_33_agentic_replay.py) |
| <a name="ch-26"></a>26 | [上下文管理与推理扩展](book/chapters/26_agentic_context_scaling.tex) |   |   |   |
| | **IV · 递归自我改进** | | | |
| <a name="ch-27"></a>27 | [外循环策略迭代](book/chapters/28_rsi_rl_foundations.tex) | [关联 38 搜索、验证与蒸馏](exercises/38_search_distill.py) | [38](reference/38_search_distill.py) | [38](tests/test_38_search_distill.py) |
| <a name="ch-28"></a>28 | [搜索、蒸馏与自我演化](book/chapters/29_rsi_search_distill_evolution.tex) | [38. 搜索、验证与蒸馏](exercises/38_search_distill.py) | [38](reference/38_search_distill.py) | [38](tests/test_38_search_distill.py) |
| <a name="ch-29"></a>29 | [模型坍塌与独立评估](book/chapters/30_rsi_grounding_limits.tex) | [关联 38 搜索、验证与蒸馏](exercises/38_search_distill.py) | [38](reference/38_search_distill.py) | [38](tests/test_38_search_distill.py) |
| | **附录** | | | |
| <a name="ch-a"></a>A | [统一目标、梯度与 KL](book/chapters/31_interview_research_guide.tex) | [关联 12 KL 数值与梯度](exercises/12_kl_gradients.py) | [12](reference/12_kl_gradients.py) | [12](tests/test_12_kl_gradients.py) |

## 运行测试

在仓库根目录使用 [uv](https://docs.astral.sh/uv/) 创建本地环境：

```bash
uv sync --python 3.11
bash run-test 2                                # 测试第 2 题的练习版
POSTTRAINLAB_TARGET=reference bash run-test 2  # 测试同题参考实现
```

省略题号即可运行全套测试。使用 VS Code 时，保存当前练习后按 `⌘⇧B`（Windows / Linux：`Ctrl+Shift+B`）即可运行对应测试。

[教材编译说明](book/README.md#build) · [返回目录 ↑](#curriculum)
