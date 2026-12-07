# PostTrainLab：LLM RL 手撕题

按 `RL-Learning/main.tex` 的顺序整理的 PyTorch 手撕题。**题目和答案分开**：[练习目录](exercises/)只含题面和 `TODO`，[参考实现](reference/)做完后再看。只用小张量和内存里的玩具环境，不需要模型、训练框架或 GPU。

笔记的 Part I–III 确实构成后训练学习主线：先理解回报和策略梯度，再理解单轮的 SFT、偏好对齐、RLVR 与蒸馏，最后扩展到带环境反馈的多轮训练。环境、数据、异步系统、上下文管理、研究诊断和 RSI 负责补足背景，并不是需要各写一个 loss 的算法。

## 基础与常规后训练

题目、参考实现和测试使用同一编号，按文件名前缀 `1_`、`2_`、`3_` 的顺序练习。

| 编号 | 题目 | 手撕范围 | `RL-Learning` 文件编号 |
| --- | --- | --- | --- |
| 1 | [Discounted Returns](exercises/1_returns.py) | Reward-to-go、终止、窗口 bootstrap | `03`、`05` |
| 2 | [Response log-probs](exercises/2_response_log_probs.py) | Causal shift、response mask、低精度稳定性 | `03`、`17` |
| 3 | [REINFORCE](exercises/3_reinforce.py) | 序列级策略梯度、固定 baseline、样本等权 | `03` |
| 4 | [GAE](exercises/4_gae.py) | Advantage、critic target、终止与窗口截断 | `04`、`05` |
| 5 | [PPO](exercises/5_ppo.py) | Actor ratio clipping 与 critic value clipping | `06` |
| 6 | [GRPO](exercises/6_grpo.py) | 组内归一化、token 裁剪、按回答归约 | `08` |
| 7 | [DPO](exercises/7_dpo.py) | 策略与参考的偏好差、数值稳定性 | `07` |
| 8 | [Masked SFT](exercises/8_masked_sft.py) | 只监督完成 token、全忽略时的零梯度 | `05b` |
| 9 | [KL 与 token reward](exercises/9_kl_estimators.py) | 采样 k1/k3、终局 reward 放在哪个位置 | `06`、`08` |
| 10 | [Bradley–Terry 奖励模型](exercises/10_reward_model.py) | 偏好打分、稳定的 pairwise NLL | `16` |

## RLVR 与蒸馏

| 编号 | 题目 | 手撕范围 | `RL-Learning` 文件编号 |
| --- | --- | --- | --- |
| 11 | [RLVR 变体](exercises/11_rlvr_variants.py) | DAPO 动态组过滤与 token mean、Dr. GRPO 固定分母、GSPO 序列比率、CISPO 冻结权重 | `10`–`12` |
| 12 | [OPD / MOPD](exercises/12_distillation.py) | 学生前缀上的局部 reverse KL、采样 token 权重、按任务选择教师 | `13`、`14`、`20` |
| 13 | [TIS](exercises/13_rollout_correction.py) | Rollout 与训练策略不一致时的截断重要性权重 | `11`、`16b` |

## Agentic RL

| 编号 | 题目 | 手撕范围 | `RL-Learning` 文件编号 |
| --- | --- | --- | --- |
| 14 | [多轮 Rollout 与掩码](exercises/14_agentic_rollout.py) | 动作与观察交替、结束与截断、只训练策略生成的 token | `17`、`18`、`21` |
| 15 | [回合级 GSPO](exercises/15_agentic_objectives.py) | 工具观察不参与比率，按回合裁剪；MT-DAPO 复用第 11 题的 action mask 归约 | `21` |
| 16 | [Turn GAE 与分支价值](exercises/16_agentic_values.py) | 截断 bootstrap 与 trace reset、VAPO 式目标拆分、VinePPO 式前缀估值 | `23` |
| 17 | [Tree-GRPO / GiGPO](exercises/17_agentic_credit.py) | 同一树前缀下的分支信用、同任务锚点的局部比较 | `22` |
| 18 | [RFT 与成功回放](exercises/18_agentic_replay.py) | 保留验证成功的恢复轨迹、回放用独立 NLL 不混入在线分组 | `20`、`25` |

先写 14 和 15，再做 16 和 17。第 15 题改变的是**裁剪单位**，第 16、17 题改变的是**信用分配**。题目取自笔记中的局部机制，不包含完整 Tree-GRPO 采样器、VAPO 长度调度、PRIME reward model 或真实工具训练。`19`、`26`、`28`–`31` 以阅读为主；`15`、`16`、`16b` 包含贯穿训练流程的约束，不另造一个 trainer。

题型参考 [Stanford CS336 Alignment](https://github.com/stanford-cs336/assignment5-alignment)、[TRL](https://huggingface.co/docs/trl/grpo_trainer) 和 [verl 多轮掩码](https://verl.readthedocs.io/en/latest/sglang_multiturn/multiturn.html)。局部信用的来源见 [Tree-GRPO](https://arxiv.org/abs/2509.21240)、[GiGPO](https://arxiv.org/abs/2505.10978) 和 [VinePPO](https://arxiv.org/abs/2410.01679)。这些是自拟练习，不是公司原题，也不是论文端到端复现。

## 验收

在服务器的项目副本根目录，用项目 `.venv` 在 **CPU** 上运行。只依赖 PyTorch，不加载模型、不准备数据、不占用 GPU。

```bash
# 按题号测单题，默认测试你写的练习
bash run-test 2

# 测全部练习
bash run-test

# 做完后，显式切换到参考实现；两边复用同一套测试
POSTTRAINLAB_TARGET=reference bash run-test
```

用 VS Code Remote SSH 打开服务器上的项目目录后，打开并保存当前题目文件，按 `⌘⇧B`（Windows/Linux 为 `Ctrl+Shift+B`），或从 `Terminal > Run Task` 选择 `PostTrainLab: Run current exercise tests`。任务只运行当前题对应的测试。

未完成会报 `NotImplementedError`，这是题库的初始状态。测试检查数值、掩码和梯度，而不是只看代码能否运行。
