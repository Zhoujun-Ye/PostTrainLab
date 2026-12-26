<div align="center">

**简体中文** · [English](README_EN.md)

<img src="assets/hello-post-training.svg" width="100%" alt="Hello Post-Training">

### 动手学大模型后训练：从策略梯度到 Agentic RL

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB)
![PyTorch 2.7.1](https://img.shields.io/badge/PyTorch-2.7.1-EE4C2C)
![CPU-Only](https://img.shields.io/badge/CPU--Only-16796A)
![29 Chapters + Appendix](https://img.shields.io/badge/29_Chapters-%2B_Appendix-365A87)
![38 Exercises](https://img.shields.io/badge/38_Exercises-16796A)
![Bilingual ZH/EN](https://img.shields.io/badge/Bilingual-ZH%2FEN-365A87)

**[开始练习](#run-tests)** · **[在线阅读教程](docs/zh/README.md)** · [课程目录](#curriculum) · [学习路线](#tracks) · [论文与实现](ALGORITHMS.md)

</div>

## 为什么是 Hello Post-Training？

照着 `trl` 或 `verl` 的多卡配方跑通训练后，你能说出哪几个 token 改变了梯度吗？在这里，你会在笔记本 CPU 上用小张量从头写出每个损失函数、掩码、KL 估计量和信用分配更新，再用测试核对数值与梯度。

| 维度 | 直接跑大型 RL 框架（如 `trl` / `verl`） | Hello Post-Training |
| :--- | :--- | :--- |
| **硬件门槛** | 通常需要多卡 GPU、模型权重与数据集 | **纯 CPU**，0 权重下载，全套测试 < 1 秒 |
| **理解深度** | 封装层次多，容易把裁剪、掩码和 KL 当成黑盒超参 | **纯 PyTorch 手撕 38 题**，精确到每个 token 的梯度流 |
| **排错反馈** | 训练跑几小时才发现奖励崩了，难定位原因 | **188 个单元测试 + 4 个对比 Demo**，直击边界与数值坑 |
| **理论衔接** | 论文公式与工程代码常常脱节 | **29 章 + 附录 A 中英双语教程**，每章直连对应代码题 |

会用 PyTorch 张量和 `backward()` 就能开始。**无需 GPU、模型权重或数据集。**

> **先猜一道题：** 模型回答了两道题，每题答两次。第一题得了 9 分和 9 分，第二题得了 0 分和 2 分。在 GRPO 中，哪个回答的组内优势最大？

<details>
<summary><b>揭晓答案，看看第 15 题是怎么测的</b></summary>

**拿 2 分的回答。** GRPO 在同一道题的回答之间做比较。两个 9 分都等于组内均值，优势都是 0。另一组均值是 1，只有 2 分的回答高于均值。

[第 15 题的测试](tests/test_15_grpo.py) 特意把分母里的 `std_eps` 设为 `0.25`。按总体标准差计算，`[0, 2]` 得到 `[-0.8, 0.8]`，`[9, 9]` 得到 `[0, 0]`。试着写出 [`group_advantages`](exercises/15_grpo.py)，再想一想：如果两个 9 分都换成 0 分，结果会变吗？

</details>

## 你将收获什么

- 从折扣回报推到策略梯度，比较 PPO、DPO 和 GRPO 各自用什么信号更新策略。
- 对照 RLVR 中的 DAPO、GSPO 和 CISPO，找出裁剪与归一化改变了哪些梯度。
- 用 OPD 在学生生成的回答上学习，区分搜索带来的收益与蒸馏后的能力提升。
- 把工具交互建模为 POMDP，用 Observation Masking 排除观测，再用 Tree-GRPO 和 GiGPO 分配步骤级信用。

## 学习全景图

```mermaid
flowchart TD
    A["I · 强化学习基础：Returns · REINFORCE · TD · GAE"] --> B["II · 大模型后训练：SFT · PPO · DPO · GRPO · DAPO · GSPO · CISPO · OPD"]
    B --> C["III · Agentic RL：POMDP · Masking · MT-GRPO · Tree-GRPO · GiGPO · VAPO"]
    C --> D["IV · 递归自我改进：Search · Verify · Distill · Grounding"]
    B -.-> E["附录 A · 统一目标、梯度与 KL 速查"]
```

<a name="tracks"></a>

## 推荐学习路线

- **路线 A · 从零系统通关**：按第 01 至 29 章顺序读，逐题完成 38 个练习，最后用附录 A 复盘梯度。
- **路线 B · 算法面试与 RLVR 速通**：先读 03、05 章，再看 07 至 12 章。用第 12、15、20 题解释 KL、组内基线和裁剪。
- **路线 C · Agentic RL 专项**：从第 09 章的组内比较出发，读 18 至 26 章，做第 31 至 37 题，追踪奖励如何传到每一步。

<a name="run-tests"></a>

## 5 分钟上手

用 [uv](https://docs.astral.sh/uv/) 在项目目录创建 Python 3.11 环境并安装 PyTorch 2.7.1：

```bash
git clone https://github.com/Zhoujun-Ye/hello-post-training.git
cd hello-post-training
uv sync --python 3.11
POSTTRAINLAB_TARGET=reference bash run-test 1
```

看到 `OK`，说明参考实现通过了测试。现在轮到你了：

1. 打开 [第 1 题](exercises/01_returns.py)，读完 `discounted_returns` 的说明，替换函数里的 `TODO`。
2. 运行 `POSTTRAINLAB_TARGET=exercises bash run-test 1` 检查自己的实现。没通过？先看[测试用例](tests/test_01_returns.py)，再对照[参考解答](reference/01_returns.py)。
3. 接着做 [第 2 题](exercises/02_response_log_probs.py)，算出回答中每个 token 的对数概率。把命令里的题号换成 `2` 即可。

<details>
<summary>怎样单独保存作业，或一次运行全部测试？</summary>

在仓库根目录执行一次 `test -e personal || cp -R exercises personal`。之后在 Git 忽略的 `personal/` 里答题，运行 `POSTTRAINLAB_TARGET=personal bash run-test 1` 检查。

省略题号即可跑完整套测试。例如 `POSTTRAINLAB_TARGET=reference bash run-test` 检查所有参考解答。默认的 `bash run-test` 检查 `exercises/`，尚未完成的题会报 `NotImplementedError`。

</details>

**纯 CPU 对比演示（每项 < 1 秒，见 [examples/README.md](examples/README.md)）**

```bash
.venv/bin/python examples/02_rlvr_compare.py
```

- [examples/01_baseline_variance.py](examples/01_baseline_variance.py) · 对比无基线、均值基线与最优基线的梯度方差
- [examples/02_rlvr_compare.py](examples/02_rlvr_compare.py) · 对比 GRPO 长度偏差与 PPO / DAPO / GSPO / CISPO 裁剪梯度
- [examples/03_agentic_mask_effect.py](examples/03_agentic_mask_effect.py) · 对比开/关 Observation Masking 与按词/按轮任务权重
- [examples/04_search_distill_loop.py](examples/04_search_distill_loop.py) · 对比真值验证蒸馏与代理奖励 Goodhart 坍塌

<a name="curriculum"></a>

## 课程目录

[强化学习基础](#foundations) · [大模型后训练](#post-training) · [Agentic RL](#agentic-rl) · [递归自我改进](#rsi) · [附录 A](#appendix)

全部 29 章与附录 A 均提供中英双语 Markdown 教程，每章直连对应 PyTorch 手撕练习。“复用”指同一题在不同章节中有不同的切入点。

<a name="foundations"></a>

### I · 强化学习基础

一条轨迹结束时才拿到奖励，之前的每个动作该分到多少？从折扣回报算起，再用基线降低策略梯度估计的方差。

| 章节 | 核心问题 | PyTorch 练习 | 对照 |
| :--- | :--- | :--- | :--- |
| <a name="ch-1"></a>[01 强化学习基本概念](docs/zh/part1-foundations/ch01_fundamentals.md) | 奖励和回报有何区别？ | 阅读 |  |
| <a name="ch-2"></a>[02 贝尔曼方程](docs/zh/part1-foundations/ch02_bellman.md) | 如何递推未来价值？ | 阅读 |  |
| <a name="ch-3"></a>[03 策略梯度与基线](docs/zh/part1-foundations/ch03_policy_gradient_baselines.md) | 基线为何能降方差？ | [1. 折扣回报](exercises/01_returns.py) | [测试](tests/test_01_returns.py) [解答](reference/01_returns.py) |
|  | | [2. 回答的逐 token 对数概率](exercises/02_response_log_probs.py) | [测试](tests/test_02_response_log_probs.py) [解答](reference/02_response_log_probs.py) |
|  | | [3. REINFORCE 与基线](exercises/03_reinforce.py) | [测试](tests/test_03_reinforce.py) [解答](reference/03_reinforce.py) |
|  | | [4. REINFORCE 训练步](exercises/04_reinforce_step.py) | [测试](tests/test_04_reinforce_step.py) [解答](reference/04_reinforce_step.py) |
| <a name="ch-4"></a>[04 价值函数、TD 与 Actor-Critic](docs/zh/part1-foundations/ch04_value_td_actor_critic.md) | TD 误差如何指导策略？ | [复用 5: 广义优势估计（GAE）](exercises/05_gae.py) | [测试](tests/test_05_gae.py) [解答](reference/05_gae.py) |
| <a name="ch-5"></a>[05 多步回报与 GAE](docs/zh/part1-foundations/ch05_nstep_gae.md) | 如何权衡偏差与方差？ | [5. 广义优势估计（GAE）](exercises/05_gae.py) | [测试](tests/test_05_gae.py) [解答](reference/05_gae.py) |

<a name="post-training"></a>

### II · 大模型后训练

给模型一条示范、一对偏好回答，或一组带分数的回答，训练目标分别怎么写？对照第 6、13、15 题，看看 SFT、DPO 和 GRPO 各自需要什么信号。

| 章节 | 核心问题 | PyTorch 练习 | 对照 |
| :--- | :--- | :--- | :--- |
| <a name="ch-6"></a>[06 中期训练、SFT 与评估](docs/zh/part2-post-training/ch06_sft_midtraining.md) | 哪些 token 计入损失？ | [6. 带掩码的 SFT 损失](exercises/06_masked_sft.py) | [测试](tests/test_06_masked_sft.py) [解答](reference/06_masked_sft.py) |
|  | | [7. SFT 训练步](exercises/07_sft_step.py) | [测试](tests/test_07_sft_step.py) [解答](reference/07_sft_step.py) |
|  | | [8. Pass@k 与 Maj@k](exercises/08_post_training_metrics.py) | [测试](tests/test_08_post_training_metrics.py) [解答](reference/08_post_training_metrics.py) |
| <a name="ch-7"></a>[07 PPO 与 KL 正则化](docs/zh/part2-post-training/ch07_ppo.md) | 裁剪和 KL 各约束什么？ | [9. PPO 裁剪与熵](exercises/09_ppo.py) | [测试](tests/test_09_ppo.py) [解答](reference/09_ppo.py) |
|  | | [10. KL 估计与逐 token 奖励](exercises/10_kl_estimators.py) | [测试](tests/test_10_kl_estimators.py) [解答](reference/10_kl_estimators.py) |
|  | | [11. PPO 训练步](exercises/11_ppo_step.py) | [测试](tests/test_11_ppo_step.py) [解答](reference/11_ppo_step.py) |
|  | | [12. KL 的数值与梯度](exercises/12_kl_gradients.py) | [测试](tests/test_12_kl_gradients.py) [解答](reference/12_kl_gradients.py) |
| <a name="ch-8"></a>[08 直接偏好优化（DPO）](docs/zh/part2-post-training/ch08_dpo.md) | 如何从偏好对学习？ | [13. DPO 损失](exercises/13_dpo.py) | [测试](tests/test_13_dpo.py) [解答](reference/13_dpo.py) |
|  | | [14. DPO 训练步](exercises/14_dpo_step.py) | [测试](tests/test_14_dpo_step.py) [解答](reference/14_dpo_step.py) |
| <a name="ch-9"></a>[09 GRPO 与组内基线](docs/zh/part2-post-training/ch09_grpo.md) | 同组同分时还有信号吗？ | [15. 组内优势估计](exercises/15_grpo.py) | [测试](tests/test_15_grpo.py) [解答](reference/15_grpo.py) |
|  | | [16. GRPO 训练步](exercises/16_grpo_step.py) | [测试](tests/test_16_grpo_step.py) [解答](reference/16_grpo_step.py) |
|  | | [17. RLOO 训练步](exercises/17_rloo_step.py) | [测试](tests/test_17_rloo_step.py) [解答](reference/17_rloo_step.py) |
|  | | [18. REINFORCE++ 训练步](exercises/18_reinforce_pp_step.py) | [测试](tests/test_18_reinforce_pp_step.py) [解答](reference/18_reinforce_pp_step.py) |
|  | | [19. 分组采样](exercises/19_group_sampling.py) | [测试](tests/test_19_group_sampling.py) [解答](reference/19_group_sampling.py) |
| <a name="ch-10"></a>[10 DAPO 与 Dr. GRPO](docs/zh/part2-post-training/ch10_dapo_drgrpo.md) | 长回答会被赋予更大权重吗？ | [20. RLVR 目标函数变体](exercises/20_rlvr_variants.py) | [测试](tests/test_20_rlvr_variants.py) [解答](reference/20_rlvr_variants.py) |
|  | | [21. DAPO 训练步](exercises/21_dapo_step.py) | [测试](tests/test_21_dapo_step.py) [解答](reference/21_dapo_step.py) |
|  | | [22. Dr. GRPO 训练步](exercises/22_dr_grpo_step.py) | [测试](tests/test_22_dr_grpo_step.py) [解答](reference/22_dr_grpo_step.py) |
| <a name="ch-11"></a>[11 GSPO 与截断重要性采样](docs/zh/part2-post-training/ch11_gspo.md) | 按序列还是按 token 算比率？ | [复用 20: RLVR 目标函数变体](exercises/20_rlvr_variants.py) | [测试](tests/test_20_rlvr_variants.py) [解答](reference/20_rlvr_variants.py) |
|  | | [23. GSPO 训练步](exercises/23_gspo_step.py) | [测试](tests/test_23_gspo_step.py) [解答](reference/23_gspo_step.py) |
|  | | [复用 29: 截断重要性采样](exercises/29_rollout_correction.py) | [测试](tests/test_29_rollout_correction.py) [解答](reference/29_rollout_correction.py) |
| <a name="ch-12"></a>[12 CISPO](docs/zh/part2-post-training/ch12_cispo.md) | 裁剪权重后梯度还在吗？ | [复用 20: RLVR 目标函数变体](exercises/20_rlvr_variants.py) | [测试](tests/test_20_rlvr_variants.py) [解答](reference/20_rlvr_variants.py) |
|  | | [24. CISPO 训练步](exercises/24_cispo_step.py) | [测试](tests/test_24_cispo_step.py) [解答](reference/24_cispo_step.py) |
| <a name="ch-13"></a>[13 On-Policy 蒸馏（OPD）](docs/zh/part2-post-training/ch13_opd.md) | 谁生成蒸馏用的回答？ | [25. 蒸馏与信用分配](exercises/25_distillation.py) | [测试](tests/test_25_distillation.py) [解答](reference/25_distillation.py) |
|  | | [26. OPD 训练步](exercises/26_opd_step.py) | [测试](tests/test_26_opd_step.py) [解答](reference/26_opd_step.py) |
| <a name="ch-14"></a>[14 多教师蒸馏（MOPD）](docs/zh/part2-post-training/ch14_mopd.md) | 教师意见不一怎么办？ | [复用 25: 蒸馏与信用分配](exercises/25_distillation.py) | [测试](tests/test_25_distillation.py) [解答](reference/25_distillation.py) |
| <a name="ch-15"></a>[15 数据筛选与课程学习](docs/zh/part2-post-training/ch15_data_curriculum.md) | 哪些题能提供组内差异？ | [复用 19: 分组采样](exercises/19_group_sampling.py) | [测试](tests/test_19_group_sampling.py) [解答](reference/19_group_sampling.py) |
| <a name="ch-16"></a>[16 奖励设计与验证器](docs/zh/part2-post-training/ch16_rewards_verifiers.md) | 高分是否意味着正确？ | [27. 奖励模型与偏差](exercises/27_reward_model.py) | [测试](tests/test_27_reward_model.py) [解答](reference/27_reward_model.py) |
|  | | [28. 奖励模型训练步](exercises/28_reward_model_step.py) | [测试](tests/test_28_reward_model_step.py) [解答](reference/28_reward_model_step.py) |
| <a name="ch-17"></a>[17 Rollout 引擎与异步 RL](docs/zh/part2-post-training/ch17_rl_systems_infra.md) | 如何校正策略滞后？ | [29. 截断重要性采样](exercises/29_rollout_correction.py) | [测试](tests/test_29_rollout_correction.py) [解答](reference/29_rollout_correction.py) |
|  | | [30. 策略滞后与校正](exercises/30_off_policy.py) | [测试](tests/test_30_off_policy.py) [解答](reference/30_off_policy.py) |

<a name="agentic-rl"></a>

### III · Agentic RL

一次工具调用包含模型的动作和环境的返回值。先标出哪些 token 应该参与训练，再研究如何把最终奖励分给不同轮次。

| 章节 | 核心问题 | PyTorch 练习 | 对照 |
| :--- | :--- | :--- | :--- |
| <a name="ch-18"></a>[18 POMDP 与观测掩码](docs/zh/part3-agentic-rl/ch18_agentic_pomdp.md) | 工具输出该参与损失吗？ | [31. 多轮采样与动作掩码](exercises/31_agentic_rollout.py) | [测试](tests/test_31_agentic_rollout.py) [解答](reference/31_agentic_rollout.py) |
| <a name="ch-19"></a>[19 环境与可验证任务](docs/zh/part3-agentic-rl/ch19_agentic_environments.md) | 如何判定任务成功？ | [32. 多轮 REINFORCE](exercises/32_agentic_step.py) | [测试](tests/test_32_agentic_step.py) [解答](reference/32_agentic_step.py) |
| <a name="ch-20"></a>[20 自博弈与世界模型](docs/zh/part3-agentic-rl/ch20_agentic_selfplay_worldmodels.md) | 谁来模拟下一步？ | 阅读 |  |
| <a name="ch-21"></a>[21 冷启动与错误恢复](docs/zh/part3-agentic-rl/ch21_agentic_coldstart.md) | 首次成功从哪里来？ | [33. RFT 与成功轨迹回放](exercises/33_agentic_replay.py) | [测试](tests/test_33_agentic_replay.py) [解答](reference/33_agentic_replay.py) |
| <a name="ch-22"></a>[22 多轮策略优化](docs/zh/part3-agentic-rl/ch22_agentic_mt_grpo.md) | 如何平衡不同轮数的轨迹？ | [34. 多轮优化目标](exercises/34_agentic_objectives.py) | [测试](tests/test_34_agentic_objectives.py) [解答](reference/34_agentic_objectives.py) |
|  | | [35. 长度偏差与任务权重](exercises/35_agentic_diagnostics.py) | [测试](tests/test_35_agentic_diagnostics.py) [解答](reference/35_agentic_diagnostics.py) |
| <a name="ch-23"></a>[23 步骤级信用分配](docs/zh/part3-agentic-rl/ch23_agentic_tree_gigpo.md) | 如何比较同一起点的分支？ | [36. Tree-GRPO 与 GiGPO](exercises/36_agentic_credit.py) | [测试](tests/test_36_agentic_credit.py) [解答](reference/36_agentic_credit.py) |
| <a name="ch-24"></a>[24 轮次级价值估计](docs/zh/part3-agentic-rl/ch24_agentic_vapo_vineppo.md) | 如何估计某一轮的价值？ | [37. 轮次级 GAE 与分支价值](exercises/37_agentic_values.py) | [测试](tests/test_37_agentic_values.py) [解答](reference/37_agentic_values.py) |
| <a name="ch-25"></a>[25 稀有成功轨迹回放](docs/zh/part3-agentic-rl/ch25_agentic_replay_hybrid.md) | 何时重用旧轨迹？ | [复用 33: RFT 与成功轨迹回放](exercises/33_agentic_replay.py) | [测试](tests/test_33_agentic_replay.py) [解答](reference/33_agentic_replay.py) |
| <a name="ch-26"></a>[26 上下文管理与推理时扩展](docs/zh/part3-agentic-rl/ch26_agentic_context_scaling.md) | 预算有限时保留哪些历史？ | 阅读 |  |

<a name="rsi"></a>

### IV · 递归自我改进

多试几次能答对，模型就学会了吗？把搜索出的正确答案蒸馏回模型，再关掉搜索，用留出集上的 Pass@1 检验。

| 章节 | 核心问题 | PyTorch 练习 | 对照 |
| :--- | :--- | :--- | :--- |
| <a name="ch-27"></a>[27 外循环策略迭代](docs/zh/part4-rsi/ch27_rsi_rl_foundations.md) | 一轮改进如何进入下一轮？ | [复用 38: 搜索、验证与蒸馏](exercises/38_search_distill.py) | [测试](tests/test_38_search_distill.py) [解答](reference/38_search_distill.py) |
| <a name="ch-28"></a>[28 搜索、蒸馏与自我演化](docs/zh/part4-rsi/ch28_rsi_search_distill_evolution.md) | 如何把搜索结果写回策略？ | [38. 搜索、验证与蒸馏](exercises/38_search_distill.py) | [测试](tests/test_38_search_distill.py) [解答](reference/38_search_distill.py) |
| <a name="ch-29"></a>[29 模型坍塌与独立评估](docs/zh/part4-rsi/ch29_rsi_grounding_limits.md) | 如何独立验证能力提升？ | [复用 38: 搜索、验证与蒸馏](exercises/38_search_distill.py) | [测试](tests/test_38_search_distill.py) [解答](reference/38_search_distill.py) |

<a name="appendix"></a>

### 附录 · 理论回顾

| 章节 | 核心问题 | PyTorch 练习 | 对照 |
| :--- | :--- | :--- | :--- |
| <a name="ch-a"></a>[附录 A 目标函数、梯度与 KL](docs/zh/appendix/appendix_a_theoretical_synthesis.md) | 数值相同，梯度也相同吗？ | [复用 12: KL 的数值与梯度](exercises/12_kl_gradients.py) | [测试](tests/test_12_kl_gradients.py) [解答](reference/12_kl_gradients.py) |

## 仓库结构

```text
docs/          中英双语教程（zh/ 与 en/，29 章 + 附录 A）
exercises/     38 道中英双语手撕练习（纯 CPU PyTorch）
reference/     38 份带注释参考解答
examples/      4 个纯 CPU 顿悟对比演示脚本
tests/         逐题单元测试与仓库契约检查
run-test       单题 / 全套 CPU 测试入口
ALGORITHMS.md  论文与实现对照
```

## 参与完善课程

发现公式、代码或翻译有问题？欢迎[提交 Issue](https://github.com/Zhoujun-Ye/hello-post-training/issues/new)，附上章号或题号、你的预期和实际结果。也欢迎用一个最小测试用例，指出现有实现漏掉的边界情况。

[论文与实现对照](ALGORITHMS.md) · [返回课程目录](#curriculum)
