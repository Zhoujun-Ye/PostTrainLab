**简体中文** · [English](../../en/part2-post-training/ch07_ppo.md) · [返回教程目录](../README.md) · [返回仓库主页](../../../README.md)

# 第 07 章 · PPO：旧回答还能用几次？

## 1. 本章导读与核心问题

生成一批长回答很贵。PPO（Proximal Policy Optimization）让我们在同一批回答上更新多轮。问题是，第一步之后，它们就不再来自当前策略。**哪些偏差可以用概率比修正，哪些必须重新采样才能看见？**

## 2. 直觉与图解

某 token 在采样时概率为 0.10，现在为 0.13，比值 $r=1.3$。设容差为 0.2，PPO 比较原始收益和裁剪收益，取较小者。试着先遮住最后一列：

| $r$ | $A$ | $rA$ | $\mathrm{clip}(r,0.8,1.2)A$ | 局部斜率 |
|---|---|---|---|---|
| 1.3 | 2 | 2.6 | 2.4 | 0 |
| 1.3 | -2 | -2.6 | -2.4 | -2 |
| 0.7 | 2 | 1.4 | 1.6 | 2 |
| 0.7 | -2 | -1.4 | -1.6 | 0 |

四项都越界，只有两项被压平。坏动作概率升得太高时，仍然得把它拉回来。单纯对比值做 Clipping 会丢掉这种纠错能力。

## 3. 核心数学与算法

### 局部换分布为什么只在起点可靠？

记冻结的采样策略为 $b=\pi_{\theta_{\mathrm{old}}}$，当前策略为 $p=\pi_\theta$。固定前缀 $s_t=(x,y_{<t})$，若 $b$ 覆盖 $p$ 的支持集，在求和中乘除 $b$ 得

$$
r_t=\frac{p(y_t\mid s_t)}{b(y_t\mid s_t)},\qquad
\mathbb{E}_ {p}[f]=\mathbb{E}_ {b}[r_tf],\qquad
\nabla_\theta r_t=r_t\nabla_\theta\log p(y_t\mid s_t).
$$

将 $f$ 换成冻结优势，未裁剪目标的梯度就是比值加权的策略梯度估计。起点 $r_t=1$，但仍需要正确的时间权重和无梯度偏差的优势估计。

看一条**新**轨迹。初始分布固定、终值为零时，把旧策略的 TD 残差按折扣求和，中间价值相消，剩下新回报减旧初值。令 $\bar{A}(s)=\sum_a p(a\mid s)A^b(s,a)$，则

$$
J(p)-J(b)=\mathbb{E}_ {p}\left[\sum_{t=0}^{T-1}\gamma^t A^b(s_t,a_t)\right],
\quad
L_b=\sum_t\gamma^t\mathbb{E}_{s\sim d_t^b}[\bar{A}(s)].
$$

$$
J(p)-J(b)-L_b=\sum_t\gamma^t\sum_s(d_t^p(s)-d_t^b(s))\bar{A}(s).
$$

起点的分布差与平均优势都为零，所以在光滑有限时域、精确优势下，误差局部为二阶。若新策略更常进入自己不擅长的前缀，旧批次就可能过于乐观。未见过的前缀没有比值可裁。

### 单侧裁剪与联合目标

$$
F(r,A)=\min(rA,\mathrm{clip}(r,1-\epsilon,1+\epsilon)A).
$$

正优势取 $A\min(r,1+\epsilon)$，负优势因不等号翻转取 $A\max(r,1-\epsilon)$。平台梯度为零，活动段为 $rA\nabla_\theta\log p$，折点广义梯度是两者的凸包。这只是未裁剪样本收益的下界，不是真实回报的下界。

教材的奖励级 KL 版本最大化以下有效 token 均值，$V^{\star}$ 在这里表示冻结回归目标：

$$
\mathbb{E}_ {t}[F(r_t,\hat{A}_ {t})-c_1(V_\phi(s_t)-V_t^{\star})^2+c_2\mathcal{H}(p_t)],
\qquad V_t^{\star}=V_t^{\mathrm{old}}+A_t^{\mathrm{raw}}.
$$

练习另做价值裁剪：令 $v_c=v_0+\mathrm{clip}(v-v_0,-\epsilon,\epsilon)$，最小化 $\frac{1}{2}\max((v-V^{\star})^2,(v_c-V^{\star})^2)$。收益取小、误差取大，都是保守地看待改进。

全词表熵 $\mathcal{H}(p)=-\sum_v p(v)\log p(v)$ 鼓励探索。记 $g=\nabla_\theta\log p$，由 $\mathbb{E}_ {p}[g]=\nabla_\theta 1=0$，乘积求导得 $\nabla_\theta\mathcal{H}=-\mathrm{Cov}_p(\log p,g)$。熵不懂任务，系数过大也会稀释成功轨迹。

### k1/k2/k3 Estimator：值对了，梯度呢？

固定参考 $q=\pi_{\mathrm{ref}}$ 不随批次刷新。固定前缀、共同正支持集下，令 $u=q/p$，$\ell=-\log u$：

$$
k_1=\ell,\qquad k_2=\frac{1}{2}\ell^2,\qquad k_3=u-1-\log u.
$$

$k_1$ 单次可负，$k_2$ 是局部二阶近似。由 $\log u\le u-1$ 和 $\mathbb{E}_ {p}[u]=1$，$k_3$ 逐点非负，且与 $k_1$ 同为 $D_{\mathrm{KL}}(p \parallel q)$ 的无偏值估计。但把样本固定后，$\nabla_\theta u=-ug$，于是

$$
\mathbb{E}_ {p}[\nabla_\theta k_3]=\mathbb{E}_ {p}[(1-u)g]=-\mathbb{E}_ {q}[g]
=\nabla_\theta D_{\mathrm{KL}}(q \parallel p).
$$

$$
\nabla_\theta D_{\mathrm{KL}}(p \parallel q)=\mathbb{E}_p[(\ell+1)g]=\mathbb{E}_p[\ell g].
$$

区别在于有没有对采样概率求导。损失级直接加 $\beta k_3$ 得到前一种期望梯度；奖励级在采样时减去 $\beta\log(b/q)$ 再冻结，起点把对数比当作 score 权重。复用旧样本时，若要估计当前动作期望，还需比值校正。

```text
b, v0 = snapshot(actor, critic)
ids, mask, log_b = sample_without_grad(b)
reward = -beta * (log_b - log_ref)
add_terminal_scores(reward, mask)
raw = masked_GAE(reward, v0, gamma, lambda, bootstrap)
target = freeze(v0 + raw)
A = freeze(whiten_valid(raw, eps=1e-8))
repeat epochs:
    log_p, v, entropy = replay_same_tokens(actor, critic, ids)
    minimize(-mean_valid(F(exp(log_p-log_b), A)) + c1*value_loss - c2*entropy)
```

## 4. 常见陷阱与工程洞察

> [!WARNING]
> 裁剪只取消该项的直接激励。其他 token、共享参数和正则项仍会移动概率。分别记录越界率和真正压平率，不能把它们当作硬信赖域。

> [!TIP]
> 先构造 critic 目标，再用有效 token 的总体标准差白化 actor 优势。采样、回放和参考打分使用相同温度；旧 log-prob 整批冻结，别每轮刷新。

## 5. 动手练习与自测

09 用上表检查严格越界，熵中禁用词贡献为零。10 用 `expm1` 减少相消，分数只加在最后有效位置。11 每轮全批更新，包含第一个 EOS；开启 `bootstrap_truncated` 时，无 EOS 的回答忽略分数，改用最后动作之后的旧价值。12 枚举词表，分别比较数值和梯度。

- [09_ppo.py](../../../exercises/09_ppo.py) · [测试](../../../tests/test_09_ppo.py) · [参考实现](../../../reference/09_ppo.py)
  `ppo_policy_loss`, `ppo_value_loss`, `masked_entropy`, `clip_fractions`
- [10_kl_estimators.py](../../../exercises/10_kl_estimators.py) · [测试](../../../tests/test_10_kl_estimators.py) · [参考实现](../../../reference/10_kl_estimators.py)
  `sampled_kl`, `shape_token_rewards`
- [11_ppo_step.py](../../../exercises/11_ppo_step.py) · [测试](../../../tests/test_11_ppo_step.py) · [参考实现](../../../reference/11_ppo_step.py)
  `ppo_step`
- [12_kl_gradients.py](../../../exercises/12_kl_gradients.py) · [测试](../../../tests/test_12_kl_gradients.py) · [参考实现](../../../reference/12_kl_gradients.py)
  `kl_objectives`, `reward_kl_surrogate`

在仓库根目录测试自己的实现：

```bash
export POSTTRAINLAB_TARGET=exercises
bash run-test 9
bash run-test 10
bash run-test 11
bash run-test 12
```

1. 为什么 $r=1.3,A=-2$ 仍有梯度，却不能保证下一步回到区间？
2. 枚举 $k_3$ 时只冻结外层概率，与连分母里的 $p$ 也冻结有什么区别？

## 6. 延伸阅读与导航

[PPO](https://arxiv.org/abs/1707.06347) · [Truly Proximal Policy Optimization](https://arxiv.org/abs/1903.07940) · [算法索引](../../../ALGORITHMS.md)

[上一章 · ch06](ch06_sft_midtraining.md) · [下一章 · ch08](ch08_dpo.md)
