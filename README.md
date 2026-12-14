# PostTrainLab：LLM RL 手撕题

38 道 PyTorch 手撕题，配合 `RL-Learning/main.tex` 学习。先在[练习目录](exercises/)完成题面里的 `TODO`，用[测试](tests/)验收，再对照[参考实现](reference/)。只用小张量和内存里的玩具环境，不需要下载模型、数据或使用 GPU。

按章节从 01 做到 38，完整训练题紧跟对应的模块题。练习、参考实现和测试使用相同的两位数文件编号，运行单题时可以省略前导零。

## 跟着 RL-Learning 练

左列是 `RL-Learning/chapters/` 的文件前缀。跨章共用一题时，先完成当前章的函数即可。

| 笔记章节 | 读完后实现 |
| --- | --- |
| **Part I：RL Foundations** | |
| `01` 基础、`02` Bellman | 先阅读，理解回报、价值和 bootstrap |
| `03` Policy Gradient / Baselines | [1. Discounted Returns](exercises/01_returns.py) → [2. Response log-probs](exercises/02_response_log_probs.py) → [3. REINFORCE、最优基线与 batch mean 偏差](exercises/03_reinforce.py) → [4. REINFORCE 完整迭代](exercises/04_reinforce_step.py) |
| `04` Value / TD / Actor-Critic、`05` n-step / GAE | [5. GAE](exercises/05_gae.py)：用显式 n-step returns 的加权和验证递推结果 |
| **Part II：LLM Post-Training** | |
| `05b` SFT / Mid-training | [6. Masked SFT](exercises/06_masked_sft.py) → [7. SFT 完整迭代](exercises/07_sft_step.py) → [8. Pass@1、无放回 Pass@k 估计与 Maj@k](exercises/08_post_training_metrics.py) |
| `06` PPO | [9. PPO、熵与裁剪诊断](exercises/09_ppo.py) → [10. KL 与 token reward](exercises/10_kl_estimators.py) → [11. 一次完整 PPO 迭代](exercises/11_ppo_step.py) → [12. KL 数值与梯度](exercises/12_kl_gradients.py) |
| `07` DPO | [13. DPO](exercises/13_dpo.py) → [14. DPO 完整迭代](exercises/14_dpo_step.py) |
| `08` GRPO | [15. GRPO / RLOO / REINFORCE++ 与二值奖励](exercises/15_grpo.py) → [16. GRPO 完整迭代](exercises/16_grpo_step.py) → [17. RLOO 完整迭代](exercises/17_rloo_step.py) → [18. REINFORCE++ 完整迭代](exercises/18_reinforce_pp_step.py) → [19. 固定预算下的混合组数量](exercises/19_group_sampling.py)，先做 `sampling_stats` |
| `10` DAPO / Dr. GRPO | [20. RLVR 变体](exercises/20_rlvr_variants.py)：先写 `informative_groups`、`overlong_penalty`、`dapo_loss`、`dr_grpo_loss` → [21. DAPO 完整迭代](exercises/21_dapo_step.py) → [22. Dr. GRPO 完整迭代](exercises/22_dr_grpo_step.py) |
| `11` GSPO | 第 20 题接着写 `gspo_loss` → [23. GSPO 完整迭代](exercises/23_gspo_step.py) |
| `12` CISPO | 第 20 题最后写 `cispo_loss` → [24. CISPO 完整迭代](exercises/24_cispo_step.py) |
| `13` OPD | [25. 蒸馏](exercises/25_distillation.py)：固定前缀 KL、局部与序列信用、混合 OPD + RLVR → [26. OPD 完整迭代](exercises/26_opd_step.py) |
| `14` MOPD | 第 25 题接着写 `mopd_token_advantages` |
| `15` 数据与课程 | 回到第 19 题写 `filter_gradients`，比较全局重采样和固定 prompt 重试的期望更新方向 |
| `16` 奖励与验证器 | [27. Bradley–Terry 奖励模型、误判率与奖励偏差](exercises/27_reward_model.py) → [28. Reward Model 完整迭代](exercises/28_reward_model_step.py) |
| `16b` RL 系统 | [29. TIS](exercises/29_rollout_correction.py) → [30. 策略滞后、引擎差异与 TIS 加权 PPO](exercises/30_off_policy.py) |
| **Part III：Agentic RL** | |
| `17` POMDP、`18` 环境 | [31. 多轮 Rollout 与掩码](exercises/31_agentic_rollout.py)，把单轮 response mask 扩展到动作和观察交替的轨迹 → [32. 多轮 REINFORCE 完整迭代](exercises/32_agentic_step.py) |
| `19` Self-play / World Models | 阅读，无独立代码题 |
| `20` Cold Start | [33. RFT 与成功回放](exercises/33_agentic_replay.py)：先写 `rft_loss` |
| `21` 多轮策略优化 | [34. 回合级 GSPO、多轮 DAPO、折扣与故障过滤](exercises/34_agentic_objectives.py) → [35. 长度偏置与任务权重](exercises/35_agentic_diagnostics.py) |
| `22` Tree-GRPO / GiGPO | [36. Tree-GRPO / GiGPO](exercises/36_agentic_credit.py) |
| `23` VAPO / VinePPO | [37. Turn GAE 与分支价值](exercises/37_agentic_values.py) |
| `25` 混合回放 | 回到第 33 题写 `hybrid_replay_loss` |
| `26` Context Scaling | 阅读，无独立代码题 |
| **Part IV：RSI / 附录** | |
| `28`–`30` 搜索、蒸馏与独立评估 | [38. Search → Verify → Distill](exercises/38_search_distill.py)：对照训练题的搜索覆盖率和留出题的单次成功率 |
| `31` 目标与梯度 | 回到第 12 题，区分 KL 的取值、采样分布与反传路径 |

完整训练题请在当前文件内从头实现，不导入其他题的答案。每题都可以独立验收。训练范围是小模型的一次迭代，不是论文系统复现。第 38 题是单步分类策略，不是多 token 生成。

### 完整训练题的约定

- **更新次数**：第 4、17 题每批只更新一次，返回的 `losses` 形状是 `[1]`。第 11、16、18、21–24 题每个 `epoch` 更新一次，`losses` 形状是 `[epochs]`。第 21 题若没有可用组则跳过更新并返回空的 `losses`。
- **采样与更新分开**：在线生成时关闭梯度，需要 `old_log_probs` 时保存实际采样分布的 log-prob。每次更新固定回答，用完整上下文做带梯度的 teacher-forced 前向。位置 `P-1+t` 预测第 `t` 个回答 token。多轮对话保留观察作为上下文，但只训练动作。
- **策略与参考模型分开**：旧策略用于重要性比率，参考模型用于 KL，不能用更新后的策略替换任何一方。采样和重算使用相同温度。第 16 题可开启参考 KL；第 26 题教师在学生生成的前缀上评分，不独立生成回答。
- **按目标选择分母**：第 7 题跨微批累计有效 token 数；第 16 题先按回答平均；第 21 题按保留的有效 token 平均，可传有限备用批次补采并开启长度惩罚；第 22 题用固定长度分母。不要把这些目标都写成同一个 mean。
- **区分终止与截断**：第 11 题默认固定时域，也可设置 `bootstrap_truncated=True`，只对未遇到 EOS 的截断轨迹使用末状态价值。第 32 题没有 critic，按有限回合回报训练；第 37 题单独练习跨边界的价值估计。
- **运行边界**：在线单轮题使用等长、无 padding 的 prompt 和变长回答，关闭 dropout，使用全词表采样。测试包含小型因果 GRU 和精确梯度算例，不覆盖分布式训练、KV cache、混合精度优化器或真实模型收敛。

第 35 题用独立的 autograd 表达式核对权重，不要求先完成第 20、34 题。第 38 题只做一轮蒸馏，留出集不参与筛选或训练；一次提升不能证明递归改进。

第 15 题对比三种信用分配：[RLOO](https://aclanthology.org/2024.acl-long.662/) 用同组其他回答作基线，按回答求和 token log-prob；GRPO 在同组内标准化；[REINFORCE++](https://arxiv.org/abs/2501.03262) 把第 10 题的 shaped token rewards 转成 reward-to-go，再用全批有效 token 做标准化。最后的 REINFORCE++-Baseline 小题只比较 advantage：先组内中心化，再在整个 batch 上标准化，不实现独立 KL loss。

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
