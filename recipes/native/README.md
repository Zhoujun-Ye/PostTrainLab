# Native 数学评估

在 GPU 服务器的项目根目录执行。先在验证集确认生成与标注流程，冻结提示和评估口径后，再评估正式留出集。

```bash
.venv/bin/python -m posttrainlab.evaluation.evaluator \
  --out outputs/base-val --splits validation --limit 32

# 有训练得到的 checkpoint 后，使用同一组评估参数。
.venv/bin/python -m posttrainlab.evaluation.evaluator \
  --checkpoint outputs/math-run-001/policy --out outputs/trained-val \
  --splits validation --limit 32
```

将 `math-run-001` 替换为实际运行编号。`manifest.json` 记录 checkpoint、数据、代码哈希和解码设置；`items.jsonl` 保留题目、目标、模型原文、终止状态、token 数与采样编号。正式评估使用 `--splits gsm8k_test svamp` 并去掉 `--limit`；如需计算 pass@k，为两边设置相同的 `--samples` 和 `--seed`。

在各自的 `items.jsonl` 上独立标注 `correct` 布尔值并写入 `judged.jsonl`，不使用训练奖励替代正确性。随后做配对比较：

```bash
.venv/bin/python -m posttrainlab.evaluation.compare \
  outputs/base-val/judged.jsonl outputs/trained-val/judged.jsonl
```
