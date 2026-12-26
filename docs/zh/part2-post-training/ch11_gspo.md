**简体中文** · [English](../../en/part2-post-training/ch11_gspo.md) · [返回教程目录](../README.md) · [返回仓库主页](../../../README.md)

# 第 11 章 · GSPO 与 TIS：两个比值，两种问题

## 1. 本章导读与核心问题

一条回答只拿到一个分数，为什么有些 token 被裁掉，有些仍在更新？另一个怪现象是，模型还没更新，训练端重算的概率就和生成端不同。**前者关乎在哪个粒度做决策，后者关乎样本到底来自哪个分布。**

Group Sequence Policy Optimization（GSPO）把裁剪移到回答级。Truncated Importance Sampling（TIS）则给引擎间的校正权重设上限。先把这两件事拆开。

## 2. 直觉与图解

假设两个有效 token 的新旧概率比分别是 1.44 和 $1/1.44$，优势为正。为方便演算，先用 0.2 的对称容差：

```text
                         token 1        token 2
ratio                     1.44           0.6944...
GRPO gate                 flat           active
GSPO mean log-ratio       (log(1.44) + log(1/1.44)) / 2 = 0
GSPO ratio                exp(0) = 1
GSPO gate                 active         active
```

第二个 token 虽然跌破下界，却是正优势，需要允许恢复。GSPO 中，两次变化恰好抵消，整条回答继续参与更新。算术平均约为 1.067，并不是这里用的量。

## 3. 核心数学与算法

### Sequence-Level Importance Ratio：先平均对数，再指数化

设 $h_{i,t}=(x,y_{i,<t})$，$b=\pi_{\theta_{\mathrm{old}}}$，$L_i$ 是有效回答长度。自回归分解给出精确序列比：

$$
r_{i,t}=\frac{\pi_\theta(y_{i,t}\mid h_{i,t})}{b(y_{i,t}\mid h_{i,t})},\qquad
\frac{\pi_\theta(y_i\mid x)}{b(y_i\mid x)}
=\prod_{t=1}^{L_i}r_{i,t}.
$$

若每步都是 1.01，1000 步的乘积已超过两万。只把运算搬到对数域能避免中间连乘溢出，却改变不了权重的尺度。GSPO 取 $L_i$ 次方根：

$$
u_i=\frac{1}{L_i}\sum_{t=1}^{L_i}
[\log\pi_\theta(y_{i,t}\mid h_{i,t})-\log b(y_{i,t}\mid h_{i,t})],
\qquad s_i=e^{u_i}=\left(\prod_t r_{i,t}\right)^{1/L_i}.
$$

现在答案是 1.01。这个几何平均是代理目标的一部分，不再是把旧序列分布精确换成新分布的重要性权重。沿用组内标准化优势 $\hat{A}_i=(R_i-\bar{R})/(\hat{\sigma}+\delta)$，每条回答只比较一次：

$$
J_{\mathrm{GSPO}}=\mathbb{E}\left[\frac{1}{G}\sum_i
\min(s_i\hat{A}_i,\mathrm{clip}(s_i,1-\epsilon_l,1+\epsilon_h)\hat{A}_i)\right].
$$

### 共享裁剪开关，不共享梯度方向

记 $g_{i,t}=\nabla_\theta\log\pi_\theta(y_{i,t}\mid h_{i,t})$。旧策略冻结，故 $\nabla_\theta u_i=\sum_t g_{i,t}/L_i$。再用指数链式法则得 $\nabla_\theta s_i=s_i\nabla_\theta u_i$。用 $I$ 表示活动分支，忽略折点和 KL，单条回答在组平均前贡献

$$
\nabla_\theta J_i^{\mathrm{GRPO}}=\frac{\hat{A}_ {i}}{L_i}\sum_t I_{i,t}r_{i,t}g_{i,t},
\qquad
\nabla_\theta J_i^{\mathrm{GSPO}}=I_i\frac{s_i\hat{A}_ {i}}{L_i}\sum_t g_{i,t}.
$$

正优势且 $s_i>1+\epsilon_h$，或负优势且 $s_i<1-\epsilon_l$ 时，$I_i=0$。起点比值全为一，两式相同。复用数据后才看得出不同：GSPO 让所有有效位置共用一个系数，但每个位置的 score 向量依然不同。

```text
ids, mask, old = sample_groups_without_grad(actor, prompts, G)
A = freeze(standardize_per_prompt(verify(ids, mask)))
repeat epochs:
    new = replay_log_probs(actor, prompts, ids)
    u = sum_valid(new - old, mask) / count_valid_per_response(mask)
    s = exp(u)
    gain = minimum(s*A, clamp(s, 1-low, 1+high)*A)
    minimize(-mean_over_responses(gain))
```

### TIS：优化之前，谁生成了数据？

同一个检查点，量化、并行、批处理和数值内核都可能使推理端分布 $a=\pi_{\mathrm{infer}}$ 与训练端旧分布 $b=\pi_{\mathrm{train}}$ 不同。把单个 token 的比值拆开：

$$
\frac{\pi_\theta}{a}=\underbrace{\frac{\pi_\theta}{b}}_ {\mathrm{update}}
\underbrace{\frac{b}{a}}_{\mathrm{engine}}.
$$

左边的整体变化可能在第一次更新前就不为一。固定前缀，若 $a$ 覆盖 $b$ 的支持集，$\rho(v)=b(v)/a(v)$ 使 $\mathbb{E}_a[\rho f]=\sum_v b(v)f(v)=\mathbb{E}_b[f]$。这只校正给定前缀的动作，不能补回没采到的前缀。

尾部 token 可能有 $a(v)=0.001,b(v)=0.02$，权重高达 20。设上限 $C=5$，对该 token 的指示函数，期望贡献从 0.02 降到 0.005。少掉的 0.015 就是截断偏差的大小。一般地，令 $(z)_ +=\max(z,0)$，由 $\min(\rho,C)=\rho-(\rho-C)_+$ 得

$$
\mathbb{E}_ {a}[\min(\rho,C)f]=\mathbb{E}_ {b}[f]-\mathbb{E}_ {a}[(\rho-C)_+f].
$$

上限越小，尾部影响越受限，但丢掉的权重越多。若 $f$ 可正可负，偏差方向不固定。令 $C$ 趋于无穷可恢复精确校正，也可能让方差重新变大。

## 4. 常见陷阱与工程洞察

> [!WARNING]
> MoE 路由切换会造成局部比值尖峰。单个 log-ratio 改变 $d$ 只让 $\log s_i$ 改变 $d/L_i$，但反向变化也可能互相掩盖。分别监控 token 尾部和序列裁剪率，别照搬 PPO 容差。

> [!NOTE]
> 引擎差异可在同一权重下出现。Policy lag 则是异步采样用旧参数，即便引擎完全一致也会发生。限制最大滞后步数是在吞吐与偏差间取舍，不等同于 TIS。

## 5. 动手练习与自测

23 用 `[B,G,T]` 返回广播优势，但损失按回答平均。保留首个 EOS，采样与回放温度一致，默认容差为 `(3e-4, 4e-4)`。回顾 20 的 `gspo_loss` 时输入为 `[N,T]`。29 单独算冻结的 `old/rollout` 概率比，只截上界，掩码外为零，不要把它加进 23 的接口。

- [23_gspo_step.py](../../../exercises/23_gspo_step.py) · [测试](../../../tests/test_23_gspo_step.py) · [参考实现](../../../reference/23_gspo_step.py)
  `gspo_step`
- 回顾：[20_rlvr_variants.py](../../../exercises/20_rlvr_variants.py) · [测试](../../../tests/test_20_rlvr_variants.py) · [参考实现](../../../reference/20_rlvr_variants.py)
  `informative_groups`, `dapo_loss`, `dr_grpo_loss`, `gspo_loss`, `cispo_loss`, `overlong_penalty`
- 回顾：[29_rollout_correction.py](../../../exercises/29_rollout_correction.py) · [测试](../../../tests/test_29_rollout_correction.py) · [参考实现](../../../reference/29_rollout_correction.py)
  `token_tis_weights`

在仓库根目录测试自己的实现：

```bash
export POSTTRAINLAB_TARGET=exercises
bash run-test 23
bash run-test 20
bash run-test 29
```

1. 当两个 token 的比值互为倒数，序列比为一是否意味着梯度为零？
2. 若推理端从不采某个训练端概率为正的 token，提高 TIS 上限能修好吗？

## 6. 延伸阅读与导航

[GSPO](https://arxiv.org/abs/2507.18071) · [TIS](https://www.opt-ml.org/papers/2025/paper116.pdf) · [AReaL](https://proceedings.neurips.cc/paper_files/paper/2025/hash/33c00862bfa29ac72ecf630a41e19352-Abstract-Conference.html) · [算法索引](../../../ALGORITHMS.md)

[上一章 · ch10](ch10_dapo_drgrpo.md) · [下一章 · ch12](ch12_cispo.md)
