**简体中文** · [English](../../en/part3-agentic-rl/ch20_agentic_selfplay_worldmodels.md) · [返回教程目录](../README.md) · [返回仓库主页](../../../README.md)

# 第 20 章 自博弈、世界模型与经验时代

## 1. 本章导读与核心问题

一个编程智能体已经能通过题库里所有题。再跑一遍，token 很多，组内却没有成败对照。偏偏每次构建还要等几分钟。这是两个不同的瓶颈：**Self-Play 改变练什么，World Model 改变在哪里练。** 两者都不该重新定义成功。

## 2. 直觉与图解

```mermaid
flowchart TD
 P["出题者: 任务和验证器"] --> C["沙箱: 有效且可重复吗？"]
 C --> I["无效: 出题得零分"]
 C --> S["有效: 独立尝试 G 次"]
 S --> R["真实结果"] --> D["难度奖励"] --> P
 R --> U["更新解题者"] --> S
 S --> L["真实转移日志"] --> M["世界模型"] --> B["短模拟分支"] --> U
```

假设出题者要求修复解析器。四次独立尝试得到 `[1,0,1,0]`。解题者分别拿到四次成绩，出题者则因找到了能力边界而得到一次高分。等解题者次次都能处理这个边界情况，同一道题就不再给出题者带来奖励。

再看下方回路：从一次真实构建失败的状态分叉，预测几种修改后的测试输出。若模拟器遇到陌生选项总会打印 `PASS`，这条看似省事的出路就要回到真实构建中核验。

## 3. 核心数学与算法

### 课程设计，而非零和博弈

两个不对称角色可以共享参数，但使用不同的提示和奖励。令二元奖励下的通过率为 $p(x)=\mathbb E_{\pi_{\mathrm{solv}},\mathcal E}[R\mid x]$。固定另一方，各自最大化：

$$
J_{\mathrm{solv}}=\mathbb E_{x\sim\pi_{\mathrm{prop}}}[p(x)],
\qquad J_{\mathrm{prop}}=\mathbb E_{x\sim\pi_{\mathrm{prop}}}[R_{\mathrm{prop}}(x)].
$$

奖励 $1-p$ 会鼓励出无解题。先把无效、平凡或不稳定的题判零分。对有效题，用缩放后的经验方差：

$$
\hat p=\frac1G\sum_{i=1}^G R_i,\quad
R_{\mathrm{prop}}=4\hat p(1-\hat p)=1-(2\hat p-1)^2.
$$

四次尝试中，通过次数从零到四，对应奖励为 0、0.75、1、0.75、0。但**把均值代入**不等于**对奖励取均值**。固定 $x$ 独立尝试时，$G\hat p$ 服从二项分布，因此

$$
\mathbb E[\hat p]=p,\quad
\mathbb E[\hat p^2]=p^2+\mathrm{Var}(\hat p)=p^2+\frac{p(1-p)}G.
$$

$$
\mathbb E[R_{\mathrm{prop}}\mid x]
=4(p-\mathbb E[\hat p^2])=4\frac{G-1}{G}p(1-p).
$$

当 $p=1/2,G=4$ 时，期望为 0.75 而非 1。只试一次，所有题都得零分。验证和评分后，可用 DAPO 或 GSPO 按各自奖励更新两类轨迹，再针对新的解题者出题。

### 模拟能走多远？

用真实转移拟合 $\hat P_\psi(o\mid h,a)$。Dyna 式训练混用模拟与真实经验，随策略变化刷新模型。为什么要刷新？比较**同一策略**在真实和模拟环境中的轨迹分布 $P,Q$，共用取值在 $[0,R_{\max}]$ 的终局奖励。

两分布的质量差总和为零，所以减去奖励区间中点不改变差值。中心化后的奖励绝对值至多为区间宽度的一半，由此引出总变差距离（TV）：

$$
|J_P-J_Q|=\left|\sum_\tau(P(\tau)-Q(\tau))(R(\tau)-R_{\max}/2)\right|
\le R_{\max} D_{\mathrm{TV}}(P,Q),
$$

$$
D_{\mathrm{TV}}(P,Q)=\frac12\sum_\tau|P(\tau)-Q(\tau)|.
$$

每次只替换一个模拟轮次。$P^{(m)}$ 前 $m$ 轮用真实核，之后用模拟核，全程由同一策略行动。

```text
P^(0)   sim    sim    sim
P^(1)   real   sim    sim
P^(2)   real   real   sim
P^(3)   real   real   real
```

把 $P-Q=\sum_{m=1}^T(P^{(m)}-P^{(m-1)})$ 展开，再用三角不等式。相邻两行直到动作 $a_m$ 都共享真实前缀。给定任一回复，后续也共享同一个条件模拟分布，其概率和为一。把后缀求和消去，只剩一处局部差异：

$$
D_{\mathrm{TV}}(P^{(m)},P^{(m-1)})=
\mathbb E_{(h_m,a_m)\sim P}
[D_{\mathrm{TV}}(P_{\mathcal E}(\cdot\mid h_m,a_m),\hat P_\psi(\cdot\mid h_m,a_m))]
=\delta_m.
$$

$$
|J_P-J_Q|\le R_{\max}\sum_{m=1}^T\delta_m
\le R_{\max}T\max_m\delta_m.
$$

终奖上限为 1，真实访问下每轮误差至多 0.02，五轮偏差上界为 0.10，并不预言一定损失一成。若逐轮累加有界奖励，对每段前缀分别套上界，$\sum_{k=1}^T k=T(T+1)/2$ 就解释了最坏情况下的二次增长。

## 4. 常见陷阱与工程洞察

> [!WARNING]
> 抛硬币的验证器有完美的通过率，却没有能力信号。把混合组解释为可学之前，先复评相同提交。方差只是选题指标，不能证明学习发生了。

> [!TIP]
> $\delta_m$ 的期望取在当前策略真实访问的分布上，而非旧验证日志。缩短分支，在沙箱约束下真实执行新动作，再更新模型。否则解题者可能只学会了模拟器在哪里出错。

## 5. 动手练习与自测

本章只读。选取混合分布图中相邻两行，标出第一处可能不同的回复。本章没有编程练习或测试命令。

1. 当 $p=1/2$ 时，题目没变，为什么把 $G$ 从 2 增至 8 会提高出题者的期望奖励？
2. 两种回复可能导致截然不同的后续动作，为什么仍能对模拟后缀求和消去？

## 6. 延伸阅读与导航

[Absolute Zero](https://arxiv.org/abs/2505.03335) · [R-Zero](https://arxiv.org/abs/2508.05004) · [Model-Based Policy Optimization](https://arxiv.org/abs/1906.08253) · [ALGORITHMS.md](../../../ALGORITHMS.md)

[上一章 · 19](ch19_agentic_environments.md) · [下一章 · 21](ch21_agentic_coldstart.md)
