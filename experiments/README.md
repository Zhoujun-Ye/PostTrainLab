# Experiments

按研究问题组织，不按训练算法组织。

- [GSM8K 学习动态](01_learning_dynamics/gsm8k_posttraining/)：验证训练、生成和独立评估能否区分格式与正确性变化。
- [RSI：自适应课程归因](02_rsi/curriculum_attribution/)：区分课程质量与适配当前策略本身的迁移收益。

每项实验先写清可证伪假设、主指标、对照及停止条件，再用 [研究运行配方](../recipes/research.md) 冻结计划。在 `findings.md` 记录证据、局限和下一步；未运行、失败或无改善都应如实标记。
