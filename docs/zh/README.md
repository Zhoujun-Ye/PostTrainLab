# Hello Post-Training · 中文教程

[课程首页](../../README.md) · [English Tutorial](../en/README.md) · [5 分钟上手](../../README.md#run-tests)

教程与配套教材逐章对应。章号和题号独立：例如第 03 章对应第 1 至 4 题。读公式时，先标出谁采样、哪些位置计入损失、梯度流向哪些参数，再用一小组数手算并对照测试。

## 符号速查

| 符号 | 含义 |
| :--- | :--- |
| $\mathcal{S}, \mathcal{A}, \mathcal{O}$ | 状态、动作和观测空间 |
| $\tau, H$ | 轨迹与时间范围 |
| $\pi_{\theta}, \pi_{\theta_{\mathrm{old}}}$ | 当前策略与更新前的策略快照 |
| $\pi_{\beta}, \pi_{\mathrm{ref}}$ | 生成样本的行为策略与 KL 正则化的参考策略 |
| $G_t, \delta_t$ | 从时刻 t 开始的回报与单步 TD 误差 |
| $V^\pi(s), Q^\pi(s,a)$ | 状态价值与动作价值 |
| $A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s)$ | 相对于状态基线的优势 |
| $r_t(\theta)$ | PPO 中当前策略与旧策略对同一动作的概率比 |
| $D_{\mathrm{KL}}(p \parallel q)$ | 从 p 到 q 的 KL 散度，期望按 p 计算 |
| $\operatorname{sg}[x]$ | 保留数值，阻断梯度，对应 PyTorch 的 `x.detach()` |

## 推荐学习路线

- **路线 A · 从零系统通关**：按第 01 至 29 章顺序读，逐题完成 38 个练习，最后用附录 A 复盘梯度。
- **路线 B · 算法面试与 RLVR 速通**：先读 03、05 章，再看 07 至 12 章。用第 12、15、20 题解释 KL、组内基线和裁剪。
- **路线 C · Agentic RL 专项**：从第 09 章的组内比较出发，读 18 至 26 章，做第 31 至 37 题，追踪奖励如何传到每一步。

## 章节与练习

全部 29 章与附录 A 正文均已就绪，并配套 [4 个纯 CPU 对比演示](../../examples/README.md)。“复用”指同一题在不同章节中有不同的切入点。

| 章节 | PyTorch 练习 |
| :--- | :--- |
| [01 强化学习基本概念](part1-foundations/ch01_fundamentals.md) | 阅读 |
| [02 贝尔曼方程](part1-foundations/ch02_bellman.md) | 阅读 |
| [03 策略梯度与基线](part1-foundations/ch03_policy_gradient_baselines.md) | [1](../../exercises/01_returns.py) · [2](../../exercises/02_response_log_probs.py) · [3](../../exercises/03_reinforce.py) · [4](../../exercises/04_reinforce_step.py) |
| [04 价值函数、TD 与 Actor-Critic](part1-foundations/ch04_value_td_actor_critic.md) | [复用 5](../../exercises/05_gae.py) |
| [05 多步回报与 GAE](part1-foundations/ch05_nstep_gae.md) | [5](../../exercises/05_gae.py) |
| [06 中期训练、SFT 与评估](part2-post-training/ch06_sft_midtraining.md) | [6](../../exercises/06_masked_sft.py) · [7](../../exercises/07_sft_step.py) · [8](../../exercises/08_post_training_metrics.py) |
| [07 PPO 与 KL 正则化](part2-post-training/ch07_ppo.md) | [9](../../exercises/09_ppo.py) · [10](../../exercises/10_kl_estimators.py) · [11](../../exercises/11_ppo_step.py) · [12](../../exercises/12_kl_gradients.py) |
| [08 直接偏好优化（DPO）](part2-post-training/ch08_dpo.md) | [13](../../exercises/13_dpo.py) · [14](../../exercises/14_dpo_step.py) |
| [09 GRPO 与组内基线](part2-post-training/ch09_grpo.md) | [15](../../exercises/15_grpo.py) · [16](../../exercises/16_grpo_step.py) · [17](../../exercises/17_rloo_step.py) · [18](../../exercises/18_reinforce_pp_step.py) · [19](../../exercises/19_group_sampling.py) |
| [10 DAPO 与 Dr. GRPO](part2-post-training/ch10_dapo_drgrpo.md) | [20](../../exercises/20_rlvr_variants.py) · [21](../../exercises/21_dapo_step.py) · [22](../../exercises/22_dr_grpo_step.py) |
| [11 GSPO 与截断重要性采样](part2-post-training/ch11_gspo.md) | [复用 20](../../exercises/20_rlvr_variants.py) · [23](../../exercises/23_gspo_step.py) · [复用 29](../../exercises/29_rollout_correction.py) |
| [12 CISPO](part2-post-training/ch12_cispo.md) | [复用 20](../../exercises/20_rlvr_variants.py) · [24](../../exercises/24_cispo_step.py) |
| [13 On-Policy 蒸馏（OPD）](part2-post-training/ch13_opd.md) | [25](../../exercises/25_distillation.py) · [26](../../exercises/26_opd_step.py) |
| [14 多教师蒸馏（MOPD）](part2-post-training/ch14_mopd.md) | [复用 25](../../exercises/25_distillation.py) |
| [15 数据筛选与课程学习](part2-post-training/ch15_data_curriculum.md) | [复用 19](../../exercises/19_group_sampling.py) |
| [16 奖励设计与验证器](part2-post-training/ch16_rewards_verifiers.md) | [27](../../exercises/27_reward_model.py) · [28](../../exercises/28_reward_model_step.py) |
| [17 Rollout 引擎与异步 RL](part2-post-training/ch17_rl_systems_infra.md) | [29](../../exercises/29_rollout_correction.py) · [30](../../exercises/30_off_policy.py) |
| [18 POMDP 与观测掩码](part3-agentic-rl/ch18_agentic_pomdp.md) | [31](../../exercises/31_agentic_rollout.py) |
| [19 环境与可验证任务](part3-agentic-rl/ch19_agentic_environments.md) | [32](../../exercises/32_agentic_step.py) |
| [20 自博弈与世界模型](part3-agentic-rl/ch20_agentic_selfplay_worldmodels.md) | 阅读 |
| [21 冷启动与错误恢复](part3-agentic-rl/ch21_agentic_coldstart.md) | [33](../../exercises/33_agentic_replay.py) |
| [22 多轮策略优化](part3-agentic-rl/ch22_agentic_mt_grpo.md) | [34](../../exercises/34_agentic_objectives.py) · [35](../../exercises/35_agentic_diagnostics.py) |
| [23 步骤级信用分配](part3-agentic-rl/ch23_agentic_tree_gigpo.md) | [36](../../exercises/36_agentic_credit.py) |
| [24 轮次级价值估计](part3-agentic-rl/ch24_agentic_vapo_vineppo.md) | [37](../../exercises/37_agentic_values.py) |
| [25 稀有成功轨迹回放](part3-agentic-rl/ch25_agentic_replay_hybrid.md) | [复用 33](../../exercises/33_agentic_replay.py) |
| [26 上下文管理与推理时扩展](part3-agentic-rl/ch26_agentic_context_scaling.md) | 阅读 |
| [27 外循环策略迭代](part4-rsi/ch27_rsi_rl_foundations.md) | [复用 38](../../exercises/38_search_distill.py) |
| [28 搜索、蒸馏与自我演化](part4-rsi/ch28_rsi_search_distill_evolution.md) | [38](../../exercises/38_search_distill.py) |
| [29 模型坍塌与独立评估](part4-rsi/ch29_rsi_grounding_limits.md) | [复用 38](../../exercises/38_search_distill.py) |
| [附录 A 目标函数、梯度与 KL](appendix/appendix_a_theoretical_synthesis.md) | [复用 12](../../exercises/12_kl_gradients.py) |
