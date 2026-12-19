<div align="center">

<img src="assets/posttrainlab.svg" width="100%" alt="PostTrainLab · LLM Post-Training &amp; Agentic RL">

### 38 道 PyTorch 手撕题，从策略梯度到多轮智能体训练

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white&labelColor=19333D)
![PyTorch 2.7.1](https://img.shields.io/badge/PyTorch-2.7.1-D54B30?style=flat-square&logo=pytorch&logoColor=white&labelColor=19333D)
![CPU only](https://img.shields.io/badge/CPU-only-087F70?style=flat-square&labelColor=19333D)

**[题目目录](#题目目录)**　·　**[运行测试](#运行测试)**　·　[参考实现](reference/)　·　[测试用例](tests/)

</div>

## 题目目录

每题均可在 CPU 上独立运行，无需下载模型权重或数据集。章节编号对应 `RL-Learning` 笔记。

| 题目 | 笔记章节 | 参考实现 | 测试用例 |
| :--- | :---: | :---: | :---: |
| **I　强化学习基础** | | | |
| [1. Discounted Returns](exercises/01_returns.py) | `03` | [参考](reference/01_returns.py) | [测试](tests/test_01_returns.py) |
| [2. Response log-probs](exercises/02_response_log_probs.py) | `03` | [参考](reference/02_response_log_probs.py) | [测试](tests/test_02_response_log_probs.py) |
| [3. REINFORCE 与基线](exercises/03_reinforce.py) | `03` | [参考](reference/03_reinforce.py) | [测试](tests/test_03_reinforce.py) |
| [4. REINFORCE 完整迭代](exercises/04_reinforce_step.py) | `03` | [参考](reference/04_reinforce_step.py) | [测试](tests/test_04_reinforce_step.py) |
| [5. GAE](exercises/05_gae.py) | `04–05` | [参考](reference/05_gae.py) | [测试](tests/test_05_gae.py) |
| **II　大模型后训练** | | | |
| [6. Masked SFT](exercises/06_masked_sft.py) | `05b` | [参考](reference/06_masked_sft.py) | [测试](tests/test_06_masked_sft.py) |
| [7. SFT 完整迭代](exercises/07_sft_step.py) | `05b` | [参考](reference/07_sft_step.py) | [测试](tests/test_07_sft_step.py) |
| [8. Pass@1、Pass@k 与 Maj@k](exercises/08_post_training_metrics.py) | `05b` | [参考](reference/08_post_training_metrics.py) | [测试](tests/test_08_post_training_metrics.py) |
| [9. PPO、熵与裁剪诊断](exercises/09_ppo.py) | `06` | [参考](reference/09_ppo.py) | [测试](tests/test_09_ppo.py) |
| [10. KL 与 token reward](exercises/10_kl_estimators.py) | `06` | [参考](reference/10_kl_estimators.py) | [测试](tests/test_10_kl_estimators.py) |
| [11. PPO 完整迭代](exercises/11_ppo_step.py) | `06` | [参考](reference/11_ppo_step.py) | [测试](tests/test_11_ppo_step.py) |
| [12. KL 数值与梯度](exercises/12_kl_gradients.py) | `06、31` | [参考](reference/12_kl_gradients.py) | [测试](tests/test_12_kl_gradients.py) |
| [13. DPO](exercises/13_dpo.py) | `07` | [参考](reference/13_dpo.py) | [测试](tests/test_13_dpo.py) |
| [14. DPO 完整迭代](exercises/14_dpo_step.py) | `07` | [参考](reference/14_dpo_step.py) | [测试](tests/test_14_dpo_step.py) |
| [15. GRPO / RLOO / REINFORCE++ 优势估计](exercises/15_grpo.py) | `08` | [参考](reference/15_grpo.py) | [测试](tests/test_15_grpo.py) |
| [16. GRPO 完整迭代](exercises/16_grpo_step.py) | `08` | [参考](reference/16_grpo_step.py) | [测试](tests/test_16_grpo_step.py) |
| [17. RLOO 完整迭代](exercises/17_rloo_step.py) | `08` | [参考](reference/17_rloo_step.py) | [测试](tests/test_17_rloo_step.py) |
| [18. REINFORCE++ 完整迭代](exercises/18_reinforce_pp_step.py) | `08` | [参考](reference/18_reinforce_pp_step.py) | [测试](tests/test_18_reinforce_pp_step.py) |
| [19. 分组采样与梯度偏差](exercises/19_group_sampling.py) | `08、15` | [参考](reference/19_group_sampling.py) | [测试](tests/test_19_group_sampling.py) |
| [20. RLVR 变体：DAPO、Dr. GRPO、GSPO、CISPO](exercises/20_rlvr_variants.py) | `10–12` | [参考](reference/20_rlvr_variants.py) | [测试](tests/test_20_rlvr_variants.py) |
| [21. DAPO 完整迭代](exercises/21_dapo_step.py) | `10` | [参考](reference/21_dapo_step.py) | [测试](tests/test_21_dapo_step.py) |
| [22. Dr. GRPO 完整迭代](exercises/22_dr_grpo_step.py) | `10` | [参考](reference/22_dr_grpo_step.py) | [测试](tests/test_22_dr_grpo_step.py) |
| [23. GSPO 完整迭代](exercises/23_gspo_step.py) | `11` | [参考](reference/23_gspo_step.py) | [测试](tests/test_23_gspo_step.py) |
| [24. CISPO 完整迭代](exercises/24_cispo_step.py) | `12` | [参考](reference/24_cispo_step.py) | [测试](tests/test_24_cispo_step.py) |
| [25. OPD / MOPD 知识蒸馏](exercises/25_distillation.py) | `13–14` | [参考](reference/25_distillation.py) | [测试](tests/test_25_distillation.py) |
| [26. OPD 完整迭代](exercises/26_opd_step.py) | `13` | [参考](reference/26_opd_step.py) | [测试](tests/test_26_opd_step.py) |
| [27. Bradley–Terry 奖励模型与奖励偏差](exercises/27_reward_model.py) | `16` | [参考](reference/27_reward_model.py) | [测试](tests/test_27_reward_model.py) |
| [28. Reward Model 完整迭代](exercises/28_reward_model_step.py) | `16` | [参考](reference/28_reward_model_step.py) | [测试](tests/test_28_reward_model_step.py) |
| [29. TIS](exercises/29_rollout_correction.py) | `16b` | [参考](reference/29_rollout_correction.py) | [测试](tests/test_29_rollout_correction.py) |
| [30. 策略滞后与 TIS 加权 PPO](exercises/30_off_policy.py) | `16b` | [参考](reference/30_off_policy.py) | [测试](tests/test_30_off_policy.py) |
| **III　Agentic RL** | | | |
| [31. 多轮 Rollout 与掩码](exercises/31_agentic_rollout.py) | `17–18` | [参考](reference/31_agentic_rollout.py) | [测试](tests/test_31_agentic_rollout.py) |
| [32. 多轮 REINFORCE 完整迭代](exercises/32_agentic_step.py) | `17–18` | [参考](reference/32_agentic_step.py) | [测试](tests/test_32_agentic_step.py) |
| [33. RFT 与混合回放](exercises/33_agentic_replay.py) | `20、25` | [参考](reference/33_agentic_replay.py) | [测试](tests/test_33_agentic_replay.py) |
| [34. 多轮 GSPO 与 DAPO](exercises/34_agentic_objectives.py) | `21` | [参考](reference/34_agentic_objectives.py) | [测试](tests/test_34_agentic_objectives.py) |
| [35. 长度偏置与任务权重](exercises/35_agentic_diagnostics.py) | `21` | [参考](reference/35_agentic_diagnostics.py) | [测试](tests/test_35_agentic_diagnostics.py) |
| [36. Tree-GRPO / GiGPO](exercises/36_agentic_credit.py) | `22` | [参考](reference/36_agentic_credit.py) | [测试](tests/test_36_agentic_credit.py) |
| [37. Turn GAE 与分支价值](exercises/37_agentic_values.py) | `23` | [参考](reference/37_agentic_values.py) | [测试](tests/test_37_agentic_values.py) |
| **IV　搜索与蒸馏** | | | |
| [38. Search → Verify → Distill](exercises/38_search_distill.py) | `28–30` | [参考](reference/38_search_distill.py) | [测试](tests/test_38_search_distill.py) |

## 运行测试

在仓库根目录使用 [uv](https://docs.astral.sh/uv/) 创建本地环境：

```bash
uv sync --python 3.11
bash run-test 2                                # 测试第 2 题的练习版
POSTTRAINLAB_TARGET=reference bash run-test 2  # 测试同题参考实现
```

省略题号即可运行全套测试。使用 VS Code 时，保存当前练习后按 `⌘⇧B`（Windows / Linux：`Ctrl+Shift+B`）即可运行对应测试。

[返回顶部 ↑](#top)
