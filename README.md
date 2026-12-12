# PostTrainLab：LLM RL 手撕题

25 道 PyTorch 手撕题，配合 `RL-Learning/main.tex` 学习。先在[练习目录](exercises/)完成题面里的 `TODO`，用[测试](tests/)验收，再对照[参考实现](reference/)。只用小张量和内存里的玩具环境，不需要下载模型、数据或使用 GPU。

按笔记中首次涉及的章节顺序从 01 做到 25。练习、参考实现和测试使用相同的两位数文件编号，运行单题时可以省略前导零。

## 跟着 RL-Learning 练

左列是 `RL-Learning/chapters/` 的文件前缀。跨章共用一题时，先完成当前章的函数即可。

| 笔记章节 | 读完后实现 |
| --- | --- |
| **Part I：RL Foundations** | |
| `01` 基础、`02` Bellman | 先阅读，理解回报、价值和 bootstrap |
| `03` Policy Gradient / Baselines | [1. Discounted Returns](exercises/01_returns.py) → [2. Response log-probs](exercises/02_response_log_probs.py) → [3. REINFORCE、最优基线与 batch mean 偏差](exercises/03_reinforce.py) |
| `04` Value / TD / Actor-Critic、`05` n-step / GAE | [4. GAE](exercises/04_gae.py)：用显式 n-step returns 的加权和验证递推结果 |
| **Part II：LLM Post-Training** | |
| `05b` SFT / Mid-training | [5. Masked SFT](exercises/05_masked_sft.py) → [6. Pass@1、无放回 Pass@k 估计与 Maj@k](exercises/06_post_training_metrics.py) |
| `06` PPO | [7. PPO、熵与裁剪诊断](exercises/07_ppo.py) → [8. KL 与 token reward](exercises/08_kl_estimators.py) → [9. 一次完整 PPO 迭代](exercises/09_ppo_step.py) → [10. KL 数值与梯度](exercises/10_kl_gradients.py) |
| `07` DPO | [11. DPO](exercises/11_dpo.py) |
| `08` GRPO | [12. GRPO / RLOO / REINFORCE++ 与二值奖励](exercises/12_grpo.py) → [13. 固定预算下的混合组数量](exercises/13_group_sampling.py)，先做 `sampling_stats` |
| `10` DAPO / Dr. GRPO | [14. RLVR 变体](exercises/14_rlvr_variants.py)：先写 `informative_groups`、`overlong_penalty`、`dapo_loss`、`dr_grpo_loss` |
| `11` GSPO | 第 14 题接着写 `gspo_loss` |
| `12` CISPO | 第 14 题最后写 `cispo_loss` |
| `13` OPD | [15. 蒸馏](exercises/15_distillation.py)：固定前缀 KL、局部与序列信用、混合 OPD + RLVR |
| `14` MOPD | 第 15 题接着写 `mopd_token_advantages` |
| `15` 数据与课程 | 回到第 13 题写 `filter_gradients`，比较全局重采样和固定 prompt 重试的期望更新方向 |
| `16` 奖励与验证器 | [16. Bradley–Terry 奖励模型、误判率与奖励偏差](exercises/16_reward_model.py) |
| `16b` RL 系统 | [17. TIS](exercises/17_rollout_correction.py) → [18. 策略滞后、引擎差异与 TIS 加权 PPO](exercises/18_off_policy.py) |
| **Part III：Agentic RL** | |
| `17` POMDP、`18` 环境 | [19. 多轮 Rollout 与掩码](exercises/19_agentic_rollout.py)，把单轮 response mask 扩展到动作和观察交替的轨迹 |
| `19` Self-play / World Models | 阅读，无独立代码题 |
| `20` Cold Start | [20. RFT 与成功回放](exercises/20_agentic_replay.py)：先写 `rft_loss` |
| `21` 多轮策略优化 | [21. 回合级 GSPO、多轮 DAPO、折扣与故障过滤](exercises/21_agentic_objectives.py) → [22. 长度偏置与任务权重](exercises/22_agentic_diagnostics.py) |
| `22` Tree-GRPO / GiGPO | [23. Tree-GRPO / GiGPO](exercises/23_agentic_credit.py) |
| `23` VAPO / VinePPO | [24. Turn GAE 与分支价值](exercises/24_agentic_values.py) |
| `25` 混合回放 | 回到第 20 题写 `hybrid_replay_loss` |
| `26` Context Scaling | 阅读，无独立代码题 |
| **Part IV：RSI / 附录** | |
| `28`–`30` 搜索、蒸馏与独立评估 | [25. Search → Verify → Distill](exercises/25_search_distill.py)：对照训练题的搜索覆盖率和留出题的单次成功率 |
| `31` 目标与梯度 | 回到第 10 题，区分 KL 的取值、采样分布与反传路径 |

第 9 题复用第 4、7、8 题，对小型策略和价值网络实际执行反向传播与参数更新。输入是预先给定的状态序列，不模拟完整自回归模型。第 22 题的测试会调用第 14、21 题，用 autograd 核对同一批轨迹的权重。第 25 题只做一轮蒸馏，留出集不参与筛选或训练；一次提升不能证明递归改进。

第 12 题对比三种信用分配：[RLOO](https://aclanthology.org/2024.acl-long.662/) 用同组其他回答作基线，按回答求和 token log-prob；GRPO 在同组内标准化；[REINFORCE++](https://arxiv.org/abs/2501.03262) 把第 8 题的 shaped token rewards 转成 reward-to-go，再用全批有效 token 做标准化。最后的 REINFORCE++-Baseline 小题只比较 advantage：先组内中心化，再在整个 batch 上标准化，不实现独立 KL loss。

题型参考 [Stanford CS336 Alignment](https://github.com/stanford-cs336/assignment5-alignment)、[TRL](https://huggingface.co/docs/trl/grpo_trainer) 和 [verl 多轮掩码](https://verl.readthedocs.io/en/latest/sglang_multiturn/multiturn.html)。局部信用的来源见 [Tree-GRPO](https://arxiv.org/abs/2509.21240)、[GiGPO](https://arxiv.org/abs/2505.10978) 和 [VinePPO](https://arxiv.org/abs/2410.01679)。这些是自拟练习，不是公司原题，也不是论文端到端复现。

## 验收

在本地仓库根目录，用项目 `.venv` 在 **CPU** 上运行。只依赖 PyTorch，不需要服务器、模型、数据或 GPU。

```bash
# 按题号测单题，默认测试你写的练习
bash run-test 2

# 测全部练习
bash run-test

# 做完后，显式切换到参考实现；两边复用同一套测试
POSTTRAINLAB_TARGET=reference bash run-test
```

用 VS Code 打开本地仓库后，打开并保存当前题目文件，按 `⌘⇧B`（Windows/Linux 为 `Ctrl+Shift+B`），或从 `Terminal > Run Task` 选择 `PostTrainLab: Run current exercise tests`。任务只运行当前题对应的测试。

未完成的函数会报 `NotImplementedError`，包括同题中后续章节的函数。测试检查数值、掩码和梯度；部分用例在无效位置放入 `NaN` 或 `Inf`，要求它们既不污染前向结果，也不污染反向梯度。参考实现通过不代表练习已完成。
