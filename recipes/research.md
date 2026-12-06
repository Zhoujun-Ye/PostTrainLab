# 研究运行配方

在 GPU 服务器的项目根目录，从计划开始，不从 GPU 数量倒推任务规模。0.6B 优先做生成和训练信号诊断；单卡能满足时按种子/对照分卡，只有单卡放不下时才考虑多卡训练。更大模型先复核非零学习信号与对照差异。不要把有活动进程的卡当作自己的配额。

```bash
# 仅检查 spec，不需要模型、数据或 GPU
.venv/bin/python -m posttrainlab.research.plan check \
  experiments/02_rsi/curriculum_attribution/spec.json

# 数据已在服务器准备好后，创建新的运行清单；不会启动训练
.venv/bin/python -m posttrainlab.research.plan init \
  experiments/02_rsi/curriculum_attribution/spec.json --run-id curriculum-pilot-001
```

`init` 生成 `outputs/<run-id>/manifest.json`，记录每个 split 文件、checkpoint 权重及 tokenizer 等配置文件、源码与原始计划的 SHA-256，并展开对照、种子和轮次。`planned` 只表示输入存在、清单已写；不验证样本间无泄漏、不保证 checkpoint 能加载，也不控制训练器消费预算。相同 run ID 不覆盖。算法训练入口由实现者添加。

训练代码按照 `arms/<arm>/seed-<seed>/round-<n>/` 写入运行目录：

| 文件 | 至少记录 |
| --- | --- |
| `metrics.jsonl` | 更新次数、实际 rollout/train/eval token、Verifier 调用、用时、失败与截断。生成 token 计入被拒绝和失败的轨迹；训练 token 计作参与 loss 的非 padding token，重复训练每次计数。 |
| `experience.jsonl` | `task_id`、任务族、策略 checkpoint、是否被选中及原因、环境反馈、终态标签；保留未录取的候选计数和成本。 |
| `policy/` | 本轮 checkpoint。第 1 轮用共享起点；后续只继承本组本 seed 的上一轮权重。 |
| `evaluation/` | 原始回答、独立正确性标注和匹配 task ID；标明留出与开发结果。 |

留出集只交给独立评估，不用于选经验、调超参或决定结束轮数；数据指纹不能代替按任务族检查重叠。冻结计划后出现的协议修改用新 run ID，并标记旧运行是否仍可比较。
