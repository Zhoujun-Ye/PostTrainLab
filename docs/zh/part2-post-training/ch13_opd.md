**简体中文** · [English](../../en/part2-post-training/ch13_opd.md) · [返回教程目录](../README.md) · [返回仓库主页](../../../README.md)

# 第 13 章 · 在学生走过的路上教它：On-Policy Distillation（OPD）

## 1. 本章导读与核心问题

老师示范用代数解题，学生开头却画了辅助线。离线 SFT 只展示了代数路线，没教学生画完线后怎么办。这就是 Exposure Bias 的一个来源。OPD 让学生自己作答，再让冻结的老师沿着学生的前缀逐步打分。

要分开问两个问题：**谁生成前缀？在前缀上比较哪一个方向的 KL？** 即便都用学生前缀和 Reverse KL，局部模仿与优化整条路径仍有区别。

## 2. 直觉与图解

设学生在三次动作间收到一次工具观察。用老师减学生的 log-prob 作即时信号，观察不计分：

```text
position       action 1   observation   action 2   action 3
mask               1           0            1          1
local gap          0           0           -2         +0.5
reward-to-go      -1.5         0           -1.5       +0.5
```

第一步两者意见一致，但走进去以后学生很难跟上老师。局部更新只纠正后面的动作；序列更新还会给入口分配负信用。单条样本不能断言入口一定不好，要在多次采样中看后续代价。

## 3. 核心数学与算法

### 两种期望

固定提示 $x$，记学生为 $p=\pi_\theta$，老师为 $q$，$h_t=(x,y_{<t})$。自回归分解 $p(y\mid x)=\prod_t p(y_t\mid h_t)$ 对老师同样成立。于是：

$$
D_{\mathrm{KL}}(q \parallel p)=C_q-\mathbb{E}_{y\sim q}\sum_t\log p(y_t\mid h_t),
$$

$$
J=-D_{\mathrm{KL}}(p \parallel q)=\mathbb{E}_{y\sim p}\sum_t r_t,\qquad
r_t=\log q(y_t\mid h_t)-\log p(y_t\mid h_t).
$$

第一式的常数与学生无关，最小化它就是老师样本上的 SFT。Forward KL 倾向覆盖老师的模式：漏掉老师赋正概率的答案，损失可趋于无穷。第二式最大化负 Reverse KL，学生把概率放在老师几乎排除的答案上代价很大；容量有限时可以集中模仿少数模式。最后再对提示池取平均。

### 为什么精确梯度要向后看？

记 $S_t=\nabla_\theta\log p(y_t\mid h_t)$。对 $\sum_y p(y)\log(q(y)/p(y))$ 用乘积法则。冻结老师后，括号内部的导数项在期望中消掉：

$$
-\sum_y p(y)\nabla_\theta\log p(y)
=-\nabla_\theta\sum_y p(y)=0.
$$

剩下的是采样分布的导数。代入 $\nabla_\theta p(y)=p(y)\sum_t S_t$ 得到 $\sum_{t,u}\mathbb{E}[S_t r_u]$。当 $u<t$，给定前缀后 $r_u$ 已确定，未来续写的条件概率求和为 1，而

$$
\mathbb{E}[S_t\mid h_t]=\sum_v\nabla_\theta p(v\mid h_t)=0.
$$

所以只能删去过去，不能删去未来。当前动作会改变未来前缀：

$$
\nabla_\theta J=\mathbb{E}_ {y\sim p}\left[\sum_t S_t\sum_{u=t}^{|y|}r_u\right].
$$

若改为固定旧学生前缀分布 $d_{\mathrm{old}}$，只最大化下一步的负 KL，同样的归一化证明只在词表内做一次：

$$
\nabla_\theta\mathbb{E}_ {h_t\sim d_{\mathrm{old}}}
[-D_{\mathrm{KL}}(p(\cdot\mid h_t) \parallel q(\cdot\mid h_t))]
=\mathbb{E}_ {h_t\sim d_{\mathrm{old}},\thinspace y_t\sim p}[S_t r_t].
$$

PPO 即便固定前缀，也能用精确优势携带未来影响。这里主动换成了即时差值。全词表求和消除给定前缀的抽样噪声，刷新 rollout 改变覆盖范围，两者都补不回未来项。

### 从局部信号到混合训练

```text
sample tasks and roll out the old student
score the same action tokens under old student and frozen teacher
local = detach(teacher_logp - old_logp)
credit = local  or  centered_outcome[:, None] + weight * local
maximize masked PPO, DAPO or CISPO gain with this credit
```

结果型 GRPO 给整条回答同一优势，OPD 则指出具体分歧。也可用冻结的学生副本做 Context Self-Distillation：仅老师看到参考解或报错 $c$，用 $\log q(y_t\mid x,c,y_{<t})$ 打分，学生仍只看正常输入。

## 4. 常见陷阱与工程洞察

> [!WARNING]
> 老师偏好不等于正确性。若老师不擅长几何，可能压制正确的辅助线解法。用独立 Verifier 检查高分歧答案，再决定 RLVR 和 OPD 的权重。

> [!TIP]
> 练习中的采样损失可为负。令 $s,t$ 为学生和老师在抽中 token 上的 log-prob。比率 $e^{s-\mathrm{sg}(s)}$ 前向为 1，反向提供 $\nabla_\theta s$。直接替换成常数会切断梯度；直接对 $s-t$ 求导又丢掉了分歧权重。

## 5. 动手练习与自测

- 主练习 [25_distillation.py](../../../exercises/25_distillation.py) · [测试](../../../tests/test_25_distillation.py) · [参考实现](../../../reference/25_distillation.py)
- 主练习 [26_opd_step.py](../../../exercises/26_opd_step.py) · [测试](../../../tests/test_26_opd_step.py) · [参考实现](../../../reference/26_opd_step.py)

练习 25 的 `mask` 为 `[B,T]`，只在动作上计入损失或信用。

- `opd_reverse_kl`：对齐 `[B,T,V]` logits，冻结老师。有 `ids` 时对有效位置平均 `exp(s - s.detach()) * (s - t).detach()`；无 ids 时逐前缀精确求 $\sum_v p_v(\log p_v-\log q_v)$ 再平均。
- `opd_token_advantages` 返回老师减旧学生；`opd_sequence_advantages` 反向累加，观察处输出零但不断链。`mopd_token_advantages` 按行选老师后取局部差值。`hybrid_advantages` 将已中心化的 `[B]` 结果广播后加上加权局部项。四者都返回脱图的 `[B,T]`，非动作清零。
- `opd_step` 独立完成一次局部更新，不导入练习 25。要求 T 至少为 1、温度有限且为正。无梯度采样，每步所有行用指定 generator 做 `torch.multinomial`，保留 EOS 0，屏蔽其后位置。用完整提示和回答一次可导重放，取 `P-1+t` 预测从 0 开始的第 t 个 token。老师在相同前缀上用 `no_grad`；仅学生采样和重放除以温度。
- 用 FP32 算概率、分数和损失。固定 `A = t - s.detach()`，最小化有效位置的 `-exp(s - s.detach()) * A` 均值。先清梯度再反传、更新，返回脱图的 `(ids, mask, loss)`，前两项为 `[B,T]`，标量为更新前的损失。

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 25
POSTTRAINLAB_TARGET=exercises bash run-test 26
```

**自测**

1. 若第一步局部差为零，什么情况下它仍会收到负的序列信用？
2. 为什么逐前缀精确计算 KL 仍不能得到完整序列梯度？

## 6. 延伸阅读与导航

[On-Policy Distillation of Language Models](https://arxiv.org/html/2306.13649) · [算法索引](../../../ALGORITHMS.md)

[上一章: 12](ch12_cispo.md) · [下一章: 14](ch14_mopd.md)
