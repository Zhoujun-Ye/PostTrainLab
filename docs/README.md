# 代码约定与路线

## 模块边界

- `core/data.py` 的 `RLExample` 适用于当前单轮任务。`prompt` 给模型；`ground_truth` 仅给验分器和评估记录，不拼进提示。不要用这个结构强行表示 SFT、偏好数据或多轮轨迹。
- `core/rollout.py` 从提示生成一条回答，保持输入顺序。`response_mask` 排除提示和 EOS 后的 padding，保留 EOS；`ended` 用于区分终止和未终止。
- `core/policy.py` 的 `response_log_prob` 返回每条回答的序列 log-prob 和式，不是逐 token 的 log-prob。后续算法需要逐 token 信号时再增加接口，不改变现有函数的返回语义。
- 新算法在 `src/posttrainlab/algorithms/<name>/` 内实现。一个文件够用就不拆；复杂后可以拆 `trainer.py`、`loss.py`、`config.py`。出现明确重复后再提取公共组件，不预设 `BaseTrainer`、统一配置或注册表。
- 环境负责样本、提示和反馈；评估接收 checkpoint，保存原始回答，并用独立标注比较。实验记录假设、变量、预算和证据，不把分析逻辑放进训练循环。

## 研究路线

学习线见 [RL-Learning 复现地图](learning-map.md)，研究线见 [实验索引](../experiments/README.md)。先在数学任务复用评估与诊断，再用小模型检验多轮机制。结论跨种子、任务族和模型规格复核后，有需要再引入 TRL、verl 或多卡运行。

第一个算法能产出 checkpoint 后就可以开始对照。以后将算法推导放到 `docs/algorithms/`，跨实验支持的观察放到 `docs/insights/`，待验证的问题放到 `docs/research_questions/`。
