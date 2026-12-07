# PostTrainLab

PostTrainLab is an open research lab for understanding how language models learn, adapt, and improve through post-training.

先用小模型复现算法和诊断学习信号，再用预算匹配的实验寻找值得放大的 RSI 机制。数学任务用来验证训练和评估流程；多轮实验用来研究自生成经验是否带来可迁移的能力，而不只是让同一批题多练几次。

## 当前结构

| 位置 | 职责 |
| --- | --- |
| [`algorithms/`](src/posttrainlab/algorithms/) | 原生算法实现。目前支持单卡 REINFORCE 与可选 EMA baseline。 |
| [`core/`](src/posttrainlab/core/) | 样本读写、本地模型加载、单轮 rollout、回答 token 掩码与序列 log-prob。 |
| [`environments/math/`](src/posttrainlab/environments/math/) | GSM8K 划分、SVAMP 读取、答题提示和整数答案验证。 |
| [`evaluation/`](src/posttrainlab/evaluation/) | 生成并保留模型原始回答，使用独立标注做配对比较。 |
| [`research/`](src/posttrainlab/research/) | 校验对照计划、固定输入指纹、展开种子和轮次；不启动训练。 |
| [`recipes/`](recipes/) | REINFORCE 训练、独立评估和研究运行配方。 |
| [`experiments/`](experiments/) | 研究问题、对照设计、结果和解释。 |
| [`docs/`](docs/) | 模块约定、路线和后续研究笔记。 |

先沿着 [RL-Learning 复现路线](docs/learning-map.md) 做前四个方法，跑通 [GSM8K 基础诊断](experiments/01_learning_dynamics/gsm8k_posttraining/)。RSI 主线从 [自适应课程归因](experiments/02_rsi/curriculum_attribution/) 开始：用固定课程和跨种子课程回放，检验“贴合当前策略”的经验是否值得额外成本。目前两项都是计划，不是训练结果。

## GPU 服务器准备

以下命令从服务器项目根目录执行。使用项目 `.venv`，数据、模型、checkpoint 和运行产物留在服务器；已存在的依赖和权重不需要重装或重复下载。

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
uv pip install -e .
HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1 \
  hf download Qwen/Qwen3-0.6B --local-dir models/weights/Qwen3-0.6B
```

把 [GSM8K 原始数据](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data) 放到服务器的 `data/raw/gsm8k/{train,test}.jsonl`，然后准备数据划分：

```bash
.venv/bin/python -m posttrainlab.environments.math.prepare_gsm8k --seed 42 --validation-size 500
```

默认输出 `data/processed/gsm8k-integer-v1/`，保留 split seed 和源文件、划分哈希。不覆盖已有划分。SVAMP 只用于额外评估，读取服务器上的 `data/raw/svamp/SVAMP.json`。

## 训练、评估与测试

数据准备好后，按 [REINFORCE 训练配方](recipes/native/reinforce.md) 使用单张 GPU。训练随机采样、只读训练集；验证与测试使用独立评估入口。

基座生成、checkpoint 对比和产物格式见 [原生评估配方](recipes/native/README.md)。评估默认贪心、关闭 thinking，不更新参数也不自动判分。训练奖励和独立的正确性标注是两个不同信号。

在训练前用 [研究运行配方](recipes/research.md) 固定数据、模型、对照、预算与轮次。默认先用 [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) 做诊断；小模型有效应后才考虑 [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) 复核，不预先占用多卡。

```bash
# 仅在 GPU 服务器的项目环境运行
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/smoke_rollout.py
```
