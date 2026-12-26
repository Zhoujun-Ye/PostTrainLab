**简体中文** · [English](../../en/part3-agentic-rl/ch22_agentic_mt_grpo.md) · [返回教程目录](../README.md) · [返回仓库主页](../../../README.md)

# 第 22 章 · 多轮策略优化：Multi-Turn GRPO、DAPO 与 GSPO

## 1. 本章导读与核心问题

一条两个 token 的查询找到了关键线索，随后模型又推理了八个 token，最后答对了。**哪一步立了功，哪一步拿到的更新权重更大？** 这不是同一个问题。Observation Masking 决定哪些位置参与训练，优势分配决定奖惩方向与大小，求平均的方式则决定这些奖惩的相对权重。

## 2. 直觉与图解

```mermaid
flowchart TD
 X["同一任务与快照"] --> A["查询: 2 个动作 token"] --> O["工具日志: 100 个 token"] --> B["推理: 8 个动作 token"] --> R["通过: 1"]
 X --> C["猜测: 2 个动作 token"] --> F["失败: 0"]
 R --> G["组内中心化"]
 F --> G
 G --> D["DAPO: 12 个动作 token"]
 G --> S["轮级 GSPO: 3 个动作轮"]
```

中心化优势为 $+1/2$ 和 $-1/2$。在旧策略处，先不折扣，把每轮动作对数概率前的系数加起来。100 个日志 token 不进入任何一个分母。

轮次 | token 平均 | 各轮等权
---|---:|---:
查询 | $2/24$ | $1/6$
推理 | $8/24$ | $1/6$
猜测 | $-2/24$ | $-1/6$

按 token 平均，推理轮的系数总量是查询轮的四倍。轮间等权消除了这种轮内长度偏差（Length Bias），却仍不知道查询才是关键。成功轨迹依然占了三个轮次中的两个。

## 3. 核心数学与算法

### 从采样到掩码 DAPO

1. 冻结 $\pi_{\theta_{\mathrm{old}}}$。每次尝试都重置沙箱，每题采样 $G$ 条。采样 token 标 1，外部注入标 0。提交、轮次用完或上下文耗尽时停止，再核验终态。
2. 统计前剔除基础设施故障。Dynamic Sampling 跳过结果无差异的组。对保留组取 $\hat{A}_i=R_i-\bar{R}$，其中 $\bar{R}$ 为有效组均值。有些 GRPO 变体还会除以组内标准差。
3. 多个更新 epoch 内固定旧得分和优势。用含工具输出的完整前缀重算新得分。对保留的轨迹定义

$$
N_i=\sum_t m_{i,t},\qquad
r_{i,t}=\frac{\pi_\theta(z_{i,t}\mid z_{i,<t})}
{\pi_{\theta_{\mathrm{old}}}(z_{i,t}\mid z_{i,<t})}.
$$

$$
f(r,A)=\min\left(rA,\mathrm{clip}(r,1-\epsilon_{\mathrm{low}},1+\epsilon_{\mathrm{high}})A\right).
$$

$$
\hat{J}_ {\mathrm{DAPO}}=\frac{\sum_{i,t}m_{i,t}f(r_{i,t},\hat{A}_i)}{\sum_i N_i}.
$$

最大化这个批次代理目标，或最小化它的负值。正优势时，上界限制继续增大概率带来的收益；负优势时，下界限制继续压低概率带来的收益。Clip-Higher 取 $\epsilon_{\mathrm{high}}>\epsilon_{\mathrm{low}}$，给有潜力的低概率动作更多上升空间。

### 长度与信用稀释

在 $\theta=\theta_{\mathrm{old}}$ 处，$r=1$ 位于裁剪区间内部，且 $\nabla_\theta r=r\nabla_\theta\log\pi_\theta$。记第 $k$ 轮动作位置集合为 $a_{i,k}$，数量为 $n_{i,k}$，此处的得分向量之和为 $g_{i,k}$：

$$
g_{i,k}=\sum_{t\in a_{i,k}}\nabla_\theta\log\pi_\theta(z_{i,t}\mid z_{i,<t}),
\qquad
\nabla_\theta\hat{J}_ {\mathrm{DAPO}}\big|_ {\theta_{\mathrm{old}}}
=\frac{\sum_i\hat{A}_ {i}\sum_k g_{i,k}}{\sum_j N_j}.
$$

标量系数总量随长度增长，但向量可能相互抵消。即使每轮一样长，还有另一重困难。假设只有第 $k^{\star}$ 轮有信息，省略轨迹下标，把未归一化的贡献拆开：

$$
\hat{g}=\hat{A} g_{k^{\star}}+\sum_{k\ne k^{\star}}\hat{A} g_k.
$$

假设非关键项均值为零，中心化后的各项互不相关，每个无关轮次的方差为 $\sigma_{\mathrm{noise}}^2$。只有关键项贡献给 $\mu=\mathbb{E}[\hat{g}]$，可展开平方范数时，每一项自己的方差都留了下来：

$$
\mathbb{E}[\Vert\hat{g}-\mu\Vert_2^2]=\sigma_{\mathrm{sig}}^2+(T-1)\sigma_{\mathrm{noise}}^2,
\quad
\mathrm{SNR}=\frac{\Vert\mu\Vert_2}{\sqrt{\sigma_{\mathrm{sig}}^2+(T-1)\sigma_{\mathrm{noise}}^2}}.
$$

若信号固定且噪声为正常数，信噪比按 $1/\sqrt{T}$ 下降。轮次相关时还要计入协方差。具体到一次失败，即便第一轮查得极好，也要承受负优势。

### 每轮只裁剪一次

GSPO 可以汇总整条序列的所有动作 token。轮级变体则在每个非空轮内先平均对数比率，再取指数：

$$
s_{i,k}=\exp\left(\frac{1}{n_{i,k}}\sum_{t\in a_{i,k}}\log r_{i,t}\right)
=\left(\prod_{t\in a_{i,k}}r_{i,t}\right)^{1/n_{i,k}}.
$$

指数求导带出 $s_{i,k}$，旧对数概率的导数为零。轨迹有 $T_i$ 个非空轮时得到

$$
\nabla_\theta s_{i,k}=\frac{s_{i,k}}{n_{i,k}}\sum_{t\in a_{i,k}}\nabla_\theta\log\pi_\theta(z_{i,t}\mid z_{i,<t}),
\qquad
\hat{J}_ {\mathrm{GSPO}}=\frac{\sum_{i,k} f(s_{i,k},\hat{A}_i)}{\sum_i T_i}.
$$

比率 2 和 0.5 得到 $s=1$：两个 token 都越界，整轮却可以不触发裁剪。几何平均做了长度归一化，并非联合似然比。因子 $1/n_{i,k}$ 正好解释了表中的轮间等权。

### 查询的价值

只有不折扣的终奖时，按下一次回复做条件分解：

$$
Q^\pi(h,a)=\sum_o P_{\mathcal{E}}(o\mid h,a)V^\pi(h,a,o).
$$

策略若读不懂诊断，就无法从查询中获益。后续策略变强后，同一查询可能反超直接猜测。若分支改由更强的教师续写，估计的就是另一种续接价值。换裁剪单位或加长日志都不能消除这个区别。

## 4. 常见陷阱与工程洞察

> [!WARNING]
> **Turn-Level Discounting** 在从 1 编号时把终局信用乘以 $\gamma_{\mathrm{turn}}^{T_i-k}$。折扣为 0.8 时，六轮中的首轮只剩 $0.8^5\approx0.328$。它偏爱距离近的动作，不保证偏爱因果上重要的动作。中心化后全零的组也不能靠折扣救活。

> [!NOTE]
> 工作进程崩溃和智能体反复重试耗尽预算，都会让日志中断。只有前者属于基础设施故障。丢掉后者既掩盖拖延代价，也改变组基线。

> [!TIP]
> **Task Weighting** 取决于归约方式。若优势绝对值相同、题量相同，两个领域分别生成 900 和 100 个动作 token，就分到 90% 和 10% 的 token 系数总量。应记录过滤后的绝对权重，不能只数题目。

## 5. 动手练习与自测

[34_agentic_objectives.py](../../../exercises/34_agentic_objectives.py) · [测试](../../../tests/test_34_agentic_objectives.py) · [参考实现](../../../reference/34_agentic_objectives.py)

[35_agentic_diagnostics.py](../../../exercises/35_agentic_diagnostics.py) · [测试](../../../tests/test_35_agentic_diagnostics.py) · [参考实现](../../../reference/35_agentic_diagnostics.py)

**34.** `turn_gspo_loss` 使用 `[B,T]` 对数概率，按轮索引给定的 `[B,K]` 优势，不一定广播整条轨迹的优势。先掩码再索引，跳过空轮，逐轮对称裁剪一次。`mt_dapo_loss` 使用 `[B,G,T]`：中心化前排除 `faults`，跳过常数组，用 `gamma ** (last_turn - turn)` 折扣中心化信用，非对称裁剪后对有效 token 平均。二者为空时均返回可求导的零，只有 `new` 接收梯度。

**35.** `token_coefficients` 返回脱离计算图的**上升**系数，而非损失导数。动作位置比较 $\hat{A}_ {i}/\sum_j N_j$ 和 $\hat{A}_ {i}/(n_{i,k}\sum_j T_j)$。逐行数实际出现的非空轮，忽略编号空洞。`task_shares` 先取系数绝对值，再按任务累加并归一化。观测、缺席任务和总量为零的批次都贡献零。它衡量网络雅可比矩阵作用前的标量权重，不是参数梯度范数。

```bash
bash run-test 34
bash run-test 35
```

1. 开篇例子中，若工具日志翻倍而动作得分和奖励不变，哪些权重会变化？
2. 为什么轮间等权仍可能惩罚失败轨迹中的正确查询？

## 6. 延伸阅读与导航

[DAPO](https://arxiv.org/abs/2503.14476) · [GSPO](https://arxiv.org/abs/2507.18071) · [GiGPO](https://arxiv.org/abs/2505.10978) · [ALGORITHMS.md](../../../ALGORITHMS.md)

[上一章 · 21](ch21_agentic_coldstart.md) · [下一章 · 23](ch23_agentic_tree_gigpo.md)
