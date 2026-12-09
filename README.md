# PostTrainLab：LLM RL 手撕题

按 `RL-Learning/main.tex` 的顺序整理的 PyTorch 手撕题。**题目和答案分开**：[练习目录](exercises/)只含题面和 `TODO`，[参考实现](reference/)做完后再看。只用小张量和内存里的玩具环境，不需要模型、训练框架或 GPU。

笔记的 Part I–III 确实构成后训练学习主线：先理解回报和策略梯度，再理解单轮的 SFT、偏好对齐、RLVR 与蒸馏，最后扩展到带环境反馈的多轮训练。环境、数据、异步系统、上下文管理、研究诊断和 RSI 负责补足背景，并不是需要各写一个 loss 的算法。

## 跟着 RL-Learning 练

按下表从上到下走，读完一章就做右边对应的实现。左列是 `RL-Learning/chapters/` 的文件前缀，顺序以 `main.tex` 的实际章节顺序为准；练习、参考实现和测试按首次出现的章节统一编号。

| 笔记章节 | 读完后实现 |
| --- | --- |
| **Part I：RL Foundations** | |
| `01` 基础、`02` Bellman | 先阅读，理解回报、价值和 bootstrap |
| `03` Policy Gradient / Baselines | [1. Discounted Returns](exercises/1_returns.py) → [2. Response log-probs](exercises/2_response_log_probs.py) → [3. REINFORCE](exercises/3_reinforce.py) |
| `04` Value / TD / Actor-Critic、`05` n-step / GAE | 学完 TD 和 GAE 后做 [4. GAE](exercises/4_gae.py) |
| **Part II：LLM Post-Training** | |
| `05b` SFT / Mid-training | [5. Masked SFT](exercises/5_masked_sft.py) |
| `06` PPO | [6. PPO](exercises/6_ppo.py)，再做 [7. KL 与 token reward](exercises/7_kl_estimators.py) |
| `07` DPO | [8. DPO](exercises/8_dpo.py) |
| `08` GRPO | [9. GRPO / RLOO / REINFORCE++](exercises/9_grpo.py) |
| `10` DAPO / Dr. GRPO | [10. RLVR 变体](exercises/10_rlvr_variants.py)：先写 `informative_groups`、`dapo_loss`、`dr_grpo_loss` |
| `11` GSPO | 第 10 题接着写 `gspo_loss` |
| `12` CISPO | 第 10 题最后写 `cispo_loss` |
| `13` OPD | [11. 蒸馏](exercises/11_distillation.py)：先写 `opd_reverse_kl` 和 `opd_token_advantages` |
| `14` MOPD | 第 11 题接着写 `mopd_token_advantages` |
| `15` 数据与课程 | 阅读，无独立代码题 |
| `16` 奖励与验证器 | [12. Bradley–Terry 奖励模型](exercises/12_reward_model.py) |
| `16b` RL 系统 | [13. TIS](exercises/13_rollout_correction.py) |
| **Part III：Agentic RL** | |
| `17` POMDP、`18` 环境 | [14. 多轮 Rollout 与掩码](exercises/14_agentic_rollout.py)，把单轮 response mask 扩展到动作和观察交替的轨迹 |
| `19` Self-play / World Models | 阅读，无独立代码题 |
| `20` Cold Start | [15. RFT 与成功回放](exercises/15_agentic_replay.py)：先写 `rft_loss` |
| `21` 多轮策略优化 | [16. 回合级 GSPO](exercises/16_agentic_objectives.py) |
| `22` Tree-GRPO / GiGPO | [17. Tree-GRPO / GiGPO](exercises/17_agentic_credit.py) |
| `23` VAPO / VinePPO | [18. Turn GAE 与分支价值](exercises/18_agentic_values.py) |
| `25` 混合回放 | 回到第 15 题写 `hybrid_replay_loss` |
| `26` Context Scaling | 阅读，无独立代码题 |
| **Part IV / 附录：`28`–`31`** | RSI 和研究诊断目前没有独立代码题 |

跨章共用一题时，先完成当前章的函数，不用提前实现后续章节的内容；整题测试里的后续函数可以等对应章节再补。

第 9 题对比三种信用分配：[RLOO](https://aclanthology.org/2024.acl-long.662/) 用同组其他回答作基线，按回答求和 token log-prob；GRPO 在同组内标准化；[REINFORCE++](https://arxiv.org/abs/2501.03262) 把第 7 题的 shaped token rewards 转成 reward-to-go，再用全批有效 token 做标准化。最后的 REINFORCE++-Baseline 小题只比较 advantage：先组内中心化，再在整个 batch 上标准化，不实现独立 KL loss。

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

未完成会报 `NotImplementedError`，这是题库的初始状态。测试检查数值、掩码和梯度，而不是只看代码能否运行。
