**简体中文** · [English](../../en/part3-agentic-rl/ch21_agentic_coldstart.md) · [返回教程目录](../README.md) · [返回仓库主页](../../../README.md)

# 第 21 章 · 冷启动、RFT 与错误恢复

## 1. 本章导读与核心问题

老师总能一次打开正确的文件，学生却先看到了 `file not found`。老师的满分示范里从来没有这段前缀。**那学生下一轮该做什么？** 冷启动（Cold Start）要让学生从自己真会走到的历史出发，也有机会走通成功路径。

## 2. 直觉与图解

```mermaid
flowchart TD
 X["寻找配置"] --> A["打开正确路径"] --> V["验证成功"]
 X --> B["打开错误路径"] --> O["环境: 文件不存在"]
 O --> C["列目录并重试"] --> V
 O --> D["原样重试直到超时"] --> F["拒绝整条轨迹"]
 V --> K["保留两条路径: 只监督动作"]
```

把中间分支里失败的调用和回复删掉，列目录就成了没来由的动作。保留现场，才能学到有上下文的 **Error Recovery**。报错是重试的条件，不是标签。失败的调用却是动作，普通 RFT 也会模仿它。这是按整条轨迹筛选的真实代价。

## 3. 核心数学与算法

### 先让成败同时出现

令 $\mathcal{T}^+(x)=\lbrace\tau:R(\tau)=1\rbrace$，$p=P_{\theta_{\mathrm{old}}}(\mathcal{T}^+(x)\mid x)$。若每条成功路径都要经过一个采样概率为零的动作，则 $p=0$。此时所有回报和中心化优势都为零，采样得到的结果奖励梯度也为零。独立尝试 $G$ 次时：

$$
P(\text{no pass})=(1-p)^G,\qquad
P(\text{mixed})=1-(1-p)^G-p^G.
$$

即使 $p=0.01$，八次尝试也有约 92% 的概率全败。$1/G$ 只是估算采样难度的尺度，并非硬阈值。另一个极端是把唯一的成功脚本背到次次照做，在确定性任务上同样失去对照。

### 为什么只模仿完美示范会累积错误

行为克隆在专家历史 $d_{\pi^{\star}}$ 上优化，部署时遇到的却是学生历史。若尚未偏航时每步偏离专家路径的条件概率恒为 $\varepsilon$，链式法则给出全程不偏航概率 $(1-\varepsilon)^T$。若只知道错误率上界，这个式子是生存概率的**下界**。恒定错误率为 2% 时，50 轮后约有 36% 全程不偏航。

第一次偏离后，余下决策可能全错。到第 $k$ 步，曾经偏离的概率至多为 $k\varepsilon$。把有界的逐步额外代价相加，得到熟悉的最坏情况量级，而不是说终局失败概率二次增长：

$$
\sum_{k=1}^T k\varepsilon=\frac{\varepsilon T(T+1)}{2}=O(\varepsilon T^2).
$$

### 拒绝采样微调（RFT）

让基础策略或教师在真实沙箱采样，保留通过验证的轨迹。只要 $p_{\mathrm{base}}(x)>0$，得到的就是条件分布：

$$
q^{\star}(\tau\mid x)=
\frac{P_{\pi_{\mathrm{base}}}(\tau\mid x)\thinspace\mathbf{1}[R(\tau)=1]}
{p_{\mathrm{base}}(x)}.
$$

固定这个目标分布，用第 18 章的轨迹分解展开前向 KL：

$$
D_{\mathrm{KL}}(q^{\star} \parallel P_\theta)
=\mathbb{E}_ {q^{\star}}\left[\log q^{\star}-\sum_k\log P_{\mathcal{E}}(o_k\mid h_k,a_k)
-\sum_k\log\pi_\theta(a_k\mid h_k)\right].
$$

$$
D_{\mathrm{KL}}(q^{\star} \parallel P_\theta)=C-
\mathbb{E}_ {q^{\star}}\left[\sum_t m_t\log\pi_\theta(z_t\mid z_{<t})\right].
$$

前两项不随学生变化，合入 $C$。可训练部分就是带掩码的负对数似然（NLL）。若目标路径概率为正，学生却给零概率，前向 KL 就是无穷大。因此它鼓励覆盖多种成功方式，却没法凭空补出样本中从未有过的恢复路径。

### 在线策略蒸馏（OPD）

另一种获得真实错误现场的办法是让学生行动，请更强的教师给已采样的动作 token 打分。将稠密的反向 KL 信号代入掩码梯度：

$$
\hat{A}_ {t}^{\mathrm{OPD}}=\log\pi_{\mathrm{teach}}(z_t\mid z_{<t})
-\log\pi_{\theta_{\mathrm{old}}}(z_t\mid z_{<t}).
$$

若教师看到了更长的日志或不同的工具定义，这两项就在比较不同的决策。必须让双方在完全相同的前缀上评价同一 token，包括失败现场。

## 4. 常见陷阱与工程洞察

> [!WARNING]
> 基础通过率为零时，RFT 分母为零。可换更强的示范者，或先从合法中间快照出发，再逐步退回原起点。要单独报告从原起点出发的成功率。

> [!TIP]
> 除 token 熵外，也要看混合组比例和不同的工具序列。同一计划换十种说法，词汇再丰富也没有多一条恢复策略。

## 5. 动手练习与自测

[33_agentic_replay.py](../../../exercises/33_agentic_replay.py) · [测试](../../../tests/test_33_agentic_replay.py) · [参考实现](../../../reference/33_agentic_replay.py)

在 `rft_loss` 中，把已验证且 $N_i=\sum_t m_{i,t}>0$ 的行放入集合 $I$。练习特意**先在轨迹内平均**再对行平均，不同于精确 KL 里的求和。长度 2 和 8 的路径若平均 NLL 分别为 1 和 3，结果是 2，而非合并 token 后的 2.6。

$$
L_{\mathrm{RFT}}=-\frac{1}{|I|}\sum_{i\in I}\frac{1}{N_i}\sum_t m_{i,t}\log p_{i,t},
\qquad L=L_{\mathrm{online}}+wL_{\mathrm{RFT}}.
$$

若 $I$ 为空，返回可求导的零。`hybrid_replay_loss` 保持传入的在线损失不变，再加上加权回放 NLL。两条分支都要接收梯度，历史成功样本不能混入当前在线组。

```bash
bash run-test 33
```

1. 恢复成功的轨迹里，哪些部分不计入 NLL，却仍被策略看到？
2. 为什么冷启动准确率更高，留给 RL 的有效组反而可能更少？

## 6. 延伸阅读与导航

[RFT](https://arxiv.org/abs/2308.01825) · [STaR](https://arxiv.org/abs/2203.14465) · [DAgger](https://arxiv.org/abs/1011.0686) · [ALGORITHMS.md](../../../ALGORITHMS.md)

[上一章 · 20](ch20_agentic_selfplay_worldmodels.md) · [下一章 · 22](ch22_agentic_mt_grpo.md)
