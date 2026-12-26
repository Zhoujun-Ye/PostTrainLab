# 四个 CPU 实验 / Four CPU demos

在仓库根目录运行。只需项目虚拟环境中的 PyTorch，无需联网或下载数据。
Run from the repo root. Only PyTorch and the standard library are needed; all inputs are synthetic.

```bash
.venv/bin/python examples/01_baseline_variance.py
.venv/bin/python examples/02_rlvr_compare.py
.venv/bin/python examples/03_agentic_mask_effect.py
.venv/bin/python examples/04_search_distill_loop.py
```

默认加载参考答案。完成对应练习后，可在命令前加 `POSTTRAINLAB_TARGET=exercises`。
The default target is `reference`. Prefix a command with `POSTTRAINLAB_TARGET=exercises` to try completed learner implementations.

## 看什么 / What to watch

1. **基线 / Baselines (03)**: 比较精确梯度、采样均值与批间方差。基线来自已知分布，不用当前批次拟合。
   All three estimators target the same gradient. In this two-action example, score weighting eliminates variance.
2. **长度与裁剪 / Length and clipping (15, 20)**: 先看短答与长答的每词梯度比，再看正确长答中两个异常词的梯度。
   GRPO gives short-answer tokens 8x the weight. DAPO keeps the 1.30 ratio active; at 1.80 only GSPO and CISPO retain gradients here, for different reasons.
3. **观测掩码 / Observation masking (31, 34, 35)**: 先排除工具输出，再比较等权任务按词或按轮分配的份额。
   Masking removes tool output from the loss. Equal turn weighting balances two three-turn tasks despite their 6 vs 54 action tokens.
4. **搜索与蒸馏 / Search and distillation (38)**: 覆盖率表示训练时两次尝试至少一次通过验证的题目比例。留出集只看单次作答的真实正确概率。
   Compare training coverage before each update with exact unaided held-out Pass@1 before and after it. Accepting a shortcut drives these metrics in opposite directions.
