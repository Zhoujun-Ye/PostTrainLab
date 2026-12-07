# 单卡 REINFORCE

从 GPU 服务器项目根目录执行。先按 [README](../../README.md) 准备 `train.jsonl`，确认空闲且已分配的 GPU，再把卡号设为 `GPU_ID`。默认使用服务器已有的 `Qwen3-0.6B`，不会从 Hub 下载模型。

```bash
CUDA_VISIBLE_DEVICES="$GPU_ID" .venv/bin/python -m posttrainlab.algorithms.reinforce.trainer \
  --run-id reinforce-ema-001
```

默认 100 步，每步抽 8 个训练问题、微批 2，学习率 `1e-6`，最多生成 384 个新 token；模型参数和优化器保留 FP32，前向用 BF16，log-softmax 用 FP32。每步从当前策略随机采样，关闭 thinking，不混入验证集或测试集。

最小化 `-mean((reward - baseline) * sum(response_token_log_probs))`。GSM8K 验分器只接受明确结束且全文唯一的 boxed 整数：答案可单独在最后一行，也可放在末尾独立的 `$$` 数学块中。EOS 计入 log-prob，提示和 EOS 后的 padding 不计。所有微批累积后只更新一次参数。默认用此前训练步的 EMA（衰减 `0.9`），不拿当批奖励减自身均值；`--baseline none` 运行标准 REINFORCE。

`outputs/<run-id>/` 下记录输入和代码指纹 `manifest.json`、逐步指标和题目 ID `metrics.jsonl`、最终模型与 tokenizer `policy/`。对比时用不同 run ID，并保持采样种子和预算一致。训练奖励只衡量当前验分规则；验证请用[独立评估配方](README.md)在验证集上匹配基座和训练 checkpoint。
