**简体中文** · [English](../../en/part2-post-training/ch14_mopd.md) · [返回教程目录](../README.md) · [返回仓库主页](../../../README.md)

# 第 14 章 · 多教师在线蒸馏（MOPD）：谁在教，谁占主导？

## 1. 本章导读与核心问题

数学题有符号判分，代码任务有测试，开放题靠评审。直接联合 RL 时，奖励尺度、噪声和回答长度都可能让某一类任务主导更新。Multi-Teacher On-Policy Distillation（MOPD）把问题拆开：各领域先用自己的环境和奖励训练专家，再让同一个学生作答，由对应专家批改。

教材引用的 DeepSeek-V4.1-Flash 报告描述了用全词表 OPD 整合 40 多位专家的阶段。即便每位老师都用同一种单位打分，**抽到同样多的题，是否就有同样大的影响？**

## 2. 直觉与图解

```text
                  student rollout       selected teacher
math   (50%)  ->     100 actions    ->       math
code   (50%)  ->     900 actions    ->       code
                  1000 total
```

各取一条，先在每条内求平均再平均，两条各占一半；把动作平铺后平均，代码占 90%。这只是平均系数，不是梯度范数的占比。如果两个方向相反，甚至可能互相抵消。

## 3. 核心数学与算法

### 先路由，再求期望

从 $P(x,d)=P(d)P(x\mid d)$ 抽题，冻结领域老师 $q_d$，学生 $p=\pi_\theta$ 生成完整回答。由全期望公式：

$$
\mathcal{L}_ {d}=\mathbb{E}_ {x\mid d}D_{\mathrm{KL}}(p(\cdot\mid x) \parallel q_d(\cdot\mid x)),\qquad
\mathcal{L}=\sum_{d=1}^M P(d)\mathcal{L}_d.
$$

混合比例和域内抽题分布固定，求导可逐项进行。沿用上一章的 $S_t=\nabla_\theta\log p(y_t\mid h_t)$，令 $r_u^{(d)}=\log q_d(y_u\mid h_u)-\log p(y_u\mid h_u)$。现在最小化正 KL，故有负号：

$$
\nabla_\theta\mathcal{L}
=-\sum_d P(d)\mathbb{E}_ {x\mid d,\thinspace y\sim p}
\left[\sum_t S_t\sum_{u=t}^{|y|} r_u^{(d)}\right].
$$

实作中常用局部近似。若有完整 logits，可直接对每个固定前缀的词表 Reverse KL 求导；若只有已采动作的分数，按下列流程。两者都不同于上式的未来累积信用。

```text
sample (domain, prompt); generate with old student
route each row to its specialist on the same prefixes
A = detach(selected_teacher_logp - old_student_logp)
zero non-actions; use A in the local ascent surrogate
```

### 分母如何改变课程

令 $g_{it}$ 为逐动作损失梯度，$L_i>0$ 为有效长度，$H_i=\sum_t g_{it}$。下面比较两种归约，并非声称它们都无偏估计原始序列目标。

$$
\hat{G}_ {\mathrm{seq}}=\frac{1}{N}\sum_i\frac{H_i}{L_i},
\qquad
\mathbb{E}[\hat{G}_{\mathrm{seq}}]=\sum_d P(d)\mathbb{E}[H_i/L_i\mid d].
$$

逐 token 平均则是两个随机和之比。记 $\bar{L}_d=\mathbb{E}[L_i\mid d]$，$\bar{g}_d=\mathbb{E}[H_i\mid d]/\bar{L}_d$。独立同分布采样且均值有限时，分子分母各除以 N，用大数定律：

$$
\hat{G}_{\mathrm{tok}}=\frac{\sum_i H_i/N}{\sum_i L_i/N}
\xrightarrow{p}\sum_d
\frac{P(d)\bar{L}_d}{\sum_j P(j)\bar{L}_j}\bar{g}_d.
$$

因此相对抽题比例，领域权重乘上了域均长与总体均长之比。若长度与难度相关，域内的 $\mathbb{E}[H_i/L_i\mid d]$ 也未必等于 $\bar{g}_d$。只调域间比例，无法消除域内长题的额外权重。

## 4. 常见陷阱与工程洞察

> [!WARNING]
> 路由不是平均老师。比如同一动作的两位老师打分为 −1、−7，旧学生为 −3。选第一位得到 +2，平均 log-prob 却得到 −1，更新方向反了。

> [!TIP]
> 分域记录有效长度、差值分布和梯度范数。起点差距大的域可能方差更高。若 $\nabla\mathcal{L}_a^\top\nabla\mathcal{L}_b<0$，沿 a 的负梯度走一小步会一阶增大 b 的损失。除了单科成绩，还要测试需要数学与代码的组合题。

> [!NOTE]
> 比较总 FLOPs 时要计入专家训练。教材引用的研究中，外部现成老师并未稳定胜过等总算力的直接 GRPO；复用学生自己的 GRPO 检查点在蒸馏阶段更高效。这是两个不同的成本口径。

## 5. 动手练习与自测

- 回顾 [25_distillation.py](../../../exercises/25_distillation.py) · [测试](../../../tests/test_25_distillation.py) · [参考实现](../../../reference/25_distillation.py)

重点重做 `mopd_token_advantages`。`old` 是 `[B,T]`，`teacher` 是 `[B,D,T]` 的已采 token 分数，`teacher_ids` 为 `[B]` 整数。第 i 行只读 `teacher[i, teacher_ids[i], :]`，减旧学生，按布尔动作掩码清零，返回脱图 `[B,T]`。可用相同前缀、不同路由的两行检查索引。

选中老师后，结果应与 `opd_token_advantages` 一致。对照 `opd_sequence_advantages` 的后缀和、`opd_reverse_kl` 的采样与全词表分支，以及 `hybrid_advantages` 的结果奖励混合，区分选老师、分信用和组合奖励。

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 25
```

**自测**

1. 按 token 平均，若代码平均长九倍，怎样调抽题比例让两域的长期 token 份额相等？
2. 为什么单域成绩都高仍可能做不好跨域任务？

## 6. 延伸阅读与导航

[DeepSeek-V4.1-Flash](https://arxiv.org/html/2609.19969v1) · [蒸馏与 GRPO 的算力比较](https://arxiv.org/html/2611.08453) · [算法索引](../../../ALGORITHMS.md)

[上一章: 13](ch13_opd.md) · [下一章: 15](ch15_data_curriculum.md)
