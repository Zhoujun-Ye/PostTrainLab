**简体中文** · [English](../../en/part2-post-training/ch15_data_curriculum.md) · [返回教程目录](../README.md) · [返回仓库主页](../../../README.md)

# 第 15 章 · 数据筛选、难度前沿与课程学习

## 1. 本章导读与核心问题

同一道题，昨天八次全错，今天偶尔答对，下周也许八次全对。对依赖组内比较的 RLVR 来说，中间阶段最容易产生对比。Curriculum Learning 要追踪这条移动的难度前沿，但**最容易产生分歧的题，是否最值得花预算？**

## 2. 直觉与图解

设两类题等概率，当前通过率分别为 0.5 和 0.1。每组独立采四次，只有既对又错才保留。

```text
family   pass rate   all pass   all fail   mixed    share after filtering
A           .5        .0625      .0625     .8750          71.8%
B           .1        .0001      .6561     .3438          28.2%
```

400 次尝试可抽 100 组，预期保留 60.94 组。若每组改为八次，哪怕每组都保留，也只有 50 组。提高单组命中率和提高预算内的有效组数是两个目标。

## 3. 核心数学与算法

### 从方差到混合组

固定策略、解码设置、长度上限和 Verifier，令 $p=p(x)=\mathbb{P}_ {y\sim\pi_{\mathrm{old}}}(R(x,y)=1)$。二值奖励满足 $R^2=R$，所以

$$
\mathrm{Var}(R\mid x)=p-p^2=\frac{1}{4}-(p-\frac{1}{2})^2.
$$

给定题目，G 次独立采样全部成功与全部失败互斥，取补集即得到混合事件 M。令原始题目分布为 $\mu$，由全概率公式和贝叶斯公式：

$$
q_G(x)=1-p^G-(1-p)^G,\qquad Z=\mathbb{E}_{x\sim\mu}[q_G(x)],
$$

$$
\mathbb{E}[N_{\mathrm{mixed}}]=\lfloor B/G\rfloor Z,\qquad
\mathbb{P}(x\mid M)=\frac{\mu(x)q_G(x)}{Z}\quad(Z>0).
$$

这里 B 按尝试次数计。G 为 1 时没有对比；共享随机性导致样本相关时，不能直接用乘方公式。

### Dynamic Sampling 会改变梯度方向吗？

设未归约的组更新为 $U$，仅用组内中心化的结果奖励，则非混合组上 $U=0$。记 $v_x=\mathbb{E}[U\mid x,M]$。三种实现如下：

```text
unfiltered: draw x, draw group, count zero updates too
global:     repeat (draw x, draw group) until mixed
per-prompt: draw x once, repeat (draw group for x) until mixed
```

$$
g_{\mathrm{raw}}=\sum_x\mu(x)q_G(x)v_x,\qquad
g_{\mathrm{global}}=\frac{g_{\mathrm{raw}}}{Z},\qquad
g_{\mathrm{retry}}=\sum_x\mu(x)v_x.
$$

因为 $\mathbb{E}[U]=\mathbb{P}(M)\mathbb{E}[U\mid M]$，固定策略、独立补抽新题、按组等权平均时，全局过滤虽改变题目直方图，却只缩放期望更新。固定题目反复尝试则逐题除以各自的接受率。若 A、B 的条件向量为 $(1,0),(0,1)$，全局得到 $(0.718,0.282)$ 左右，逐题却是 $(0.5,0.5)$。

### 真正关心的是迁移

对题目 x 的期望上升方向 $g_x$ 做普通小步更新，目标表现的一阶增益除以步长和期望成本 $c_x>0$ 为

$$
\frac{\nabla_\theta J_{\mathrm{target}}^\top g_x}{c_x}
=\frac{\Vert\nabla_\theta J_{\mathrm{target}}\Vert\thinspace\Vert g_x\Vert\cos\alpha}{c_x}.
$$

目标梯度通常未知。通过率看不到夹角 $\alpha$，也看不到长生成或工具调用的成本。若分歧来自判分噪声，方差很高也未必能迁移。

## 4. 常见陷阱与工程洞察

> [!WARNING]
> 若丢弃组仍有 KL 梯度、分母是随机有效 token 数，或补抽时换了提议分布，就不能直接套用全局缩放结论。逐题重试平均要抽 $1/q_G(x)$ 组，零接受率时永远等不到。

> [!TIP]
> 按模板去重，整族留出评估，避免把熟悉题型当作迁移。先用短预算降低延迟，跟踪截断率再逐步放宽。若工具语法始终出错或几乎零通过，先用示范或 [OPD](ch13_opd.md) 搭桥，再回到结果奖励。

## 5. 动手练习与自测

- 回顾 [19_group_sampling.py](../../../exercises/19_group_sampling.py) · [测试](../../../tests/test_19_group_sampling.py) · [参考实现](../../../reference/19_group_sampling.py)

- `sampling_stats`：输入 `[N]` 通过率和归一化提议权重，返回脱图的混合概率向量、期望组数标量、过滤后分布。无法接受时返回全零权重。G 小于 1 或预算为负时报 `ValueError`。
- `filter_gradients`：`updates[N,D]` 已经是混合条件下的均值。按未过滤、全局补抽、逐题重试的顺序返回三个脱图 `[D]` 向量。正权重题若无法接受，抛出 `ValueError`。

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 19
```

**自测**

1. 为什么保留题目的比例发生变化，期望梯度却可能不转向？
2. 如何区分一道题真的太难，还是正确解总被长度预算截断？

## 6. 延伸阅读与导航

[DeepSeek-V4.1-Flash Sec. 5.1](https://arxiv.org/html/2609.19969v1#S5.SS1) · [算法索引](../../../ALGORITHMS.md)

[上一章: 14](ch14_mopd.md) · [下一章: 16](ch16_rewards_verifiers.md)
