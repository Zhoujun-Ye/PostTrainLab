**简体中文** · [English](../../en/part1-foundations/ch03_policy_gradient_baselines.md) · [返回教程目录](../README.md) · [返回仓库主页](../../../README.md)

# 第 03 章 · Policy Gradient、REINFORCE 与 Baseline

## 本章导读与核心问题

单元测试只返回通过或失败。测试程序没法求导，抽到的 token ID 也没法求导。但有个量**可以求导**：模型给这份回答分配的概率。REINFORCE 正是从这里入手，直接更新预训练或 SFT 策略，不必先为整个词表拟合动作价值表。

每个 token 的对数概率梯度该乘上什么数？我们依次推导整条轨迹的回报、从当前步开始的 Reward-to-Go，以及减掉基线（Baseline）的回报。它们可以给出相同的期望梯度，单次更新却大不相同。

## 直觉与图解

先看只有一个 token 的回答。正确选项概率 $p=0.8$，由一个 logit $z$ 控制，$p=1/(1+\exp(-z))$。分别对两个选项的对数概率求导，得到分数函数（score）$1-p$ 和 $-p$。

```text
            prob    R    score    R*score    (R-0.2)*score
pass        0.8     1     0.2       0.2           0.16
fail        0.2     0    -0.8       0             0.16
```

后两列按概率加权都得到 $0.16=p(1-p)$，恰好是期望奖励的导数。最后一列更特别，**每一次抽样**都给出精确答案。明明平均奖励是 0.8，为什么最好的基线却是 0.2？留意失败时 score 的绝对值有多大。

## 核心数学与算法

### 1. 对分布求导

从 1 开始编号，令 $s_t=(x,y_{<t})$。先假设奖励函数本身不显含策略参数，回答长度有上限，$0<\gamma\le1$。我们要最大化

$$
J(\theta)=\mathbb{E}_ {x\sim\mathcal{D},\ y\sim\pi_\theta(\cdot\mid x)}[R(x,y)],
\qquad R(x,y)=\sum_{k=1}^T\gamma^{k-1}r_k.
$$

对正的似然有 $\nabla_\theta f=f\nabla_\theta\log f$。固定 $x$，逐项使用这个恒等式。取对数把第 01 章的概率连乘变成求和，记各 token 的 score 为 $g_t=\nabla_\theta\log\pi_\theta(y_t\mid s_t)$：

$$
\nabla_\theta\sum_y\pi_\theta(y\mid x)R(x,y)
=\sum_y\pi_\theta(y\mid x)R(x,y)\sum_t g_t
=\mathbb{E}\left[\sum_t\sum_k\gamma^{k-1}g_t r_k\mid x\right].
$$

### 2. 用因果性去掉过去的奖励

固定前缀后，概率之和恒为 1，所以 score 的条件均值为零：

$$
\mathbb{E}[g_t\mid s_t]=\sum_{v\in\mathcal{V}}\pi_\theta(v\mid s_t)
\nabla_\theta\log\pi_\theta(v\mid s_t)
=\nabla_\theta\sum_v\pi_\theta(v\mid s_t)=0.
$$

当 $k<t$ 时，先把所有后缀求和，它们的条件概率之和为 1。此时前缀已经确定了 $r_k$，所以 $\mathbb{E}[g_t r_k]=\mathbb{E}[r_k\mathbb{E}[g_t\mid s_t]]=0$。单条轨迹上这些乘积未必是零，留下它们只会引入过去奖励的波动。对剩余项拆出 $\gamma^{k-1}=\gamma^{t-1}\gamma^{k-t}$，再对提示词取平均，得到 **token 级策略梯度定理**：

$$
G_t=\sum_{k=t}^T\gamma^{k-t}r_k,\qquad
\nabla_\theta J=\mathbb{E}\left[\sum_{t=1}^T\gamma^{t-1}g_t G_t\right].
$$

奖励为 $(2,4)$、$\gamma=0.5$ 时，Reward-to-Go 是 $(4,4)$，梯度权重却是 $(4,2)$。若只有终局奖励且 $\gamma=1$，所有 token 共享一个结果，但各自的梯度向量依然不同。

### 3. 减去不依赖当前动作的基线

只看前缀的数满足 $\mathbb{E}[g_t b(s_t)\mid s_t]=b(s_t)\mathbb{E}[g_t\mid s_t]=0$。再对前缀求平均仍为零。因此把 $G_t$ 换成 $G_t-b(s_t)$ 不改变期望梯度。取 $b=V^\pi$ 时，给定 $(s_t,y_t)$ 后，新权重的条件均值恰好是 $Q^\pi(s_t,y_t)-V^\pi(s_t)=A^\pi(s_t,y_t)$。

要实现梯度上升 $\theta\gets\theta+\alpha\hat{g}$，可以固定当前策略采出的样本，最小化下面的代理损失。停止梯度 $\mathrm{sg}$ 保留数值但截断求导路径。令 $b=0$ 就是基础版 REINFORCE。

$$
L=-\frac{1}{B}\sum_{i=1}^B\sum_{t=1}^{T_i}\gamma^{t-1}
\mathrm{sg}[G_{i,t}-b(s_{i,t})]\log\pi_\theta(y_{i,t}\mid s_{i,t}).
$$

```text
repeat:
    prompts = sample(dataset, B)
    answers, mask = rollout_without_grad(policy, prompts)
    r = token_rewards(answers, mask)  # include terminal score
    for each response i:
        G = 0
        for t = last_valid(i) ... 1:
            G = r[i,t] + gamma * G
            weight[i,t] = gamma**(t-1) * (G - baseline(prefix[i,t]))
    logp = replay_with_grad(policy, prompts, answers)
    loss = -sum_valid(stop_gradient(weight) * logp, mask) / B
    zero_grad(); backward(loss); step()
```

### 4. 哪个基线最能降低方差

固定一个状态和一步决策，记 $h=g(G-b)$，$w=\Vert g\Vert_2^2$。各参数方向的方差之和，即条件协方差矩阵的迹，为 $\mathbb{E}[\Vert h\Vert_2^2\mid s]-\Vert\mathbb{E}[h\mid s]\Vert_2^2$。第二项与 $b$ 无关，只需对第一项求导：

$$
\frac{d}{db}\mathbb{E}[w(G-b)^2\mid s]
=2b\mathbb{E}[w\mid s]-2\mathbb{E}[wG\mid s].
$$

二阶导数为 $2\mathbb{E}[w\mid s]$。当它为正时，唯一最优解及其与价值基线的差为

$$
b^{\star}(s)=\frac{\mathbb{E}[wG\mid s]}{\mathbb{E}[w\mid s]},\qquad
b^{\star}(s)-V^\pi(s)=\frac{\mathrm{Cov}(w,G\mid s)}{\mathbb{E}[w\mid s]}.
$$

开头例子里，比值是 $0.032/0.16=0.2$。失败样本的梯度大，给它配错权重的代价也更高。逐样本计算大模型梯度范数很贵，因此常用学习得到的前缀价值做基线，但它不一定是方差最小的选择。

### 5. 同一道题的多份答案如何互相参照

同一个提示词独立抽 $B\ge2$ 份回答。固定其余回答，它们的留一均值（LOO）$\bar{R}_{-i}$ 在给定提示词后与第 $i$ 份回答独立，因此可以用零均值证明。若把自己也算进来，便有

$$
R_i-\bar{R}=R_i-\frac{R_i+(B-1)\bar{R}_ {-i}}{B}
=\frac{B-1}{B}(R_i-\bar{R}_{-i}).
$$

期望序列梯度也按同一比例缩小。两份奖励为 1 和 0，包含自身时权重为 $\pm0.5$，留一则是 $\pm1$。另一个便宜的做法是标量 EMA：先用旧基线算权重，**再**更新 $b\gets\beta b+(1-\beta)\bar{R}$，$\beta$ 常取 0.9 到 0.999。代价是无法区分题目难度和前缀位置。

## 常见陷阱与工程洞察

> [!WARNING]
> **权重为正，概率也可能下降。** 记序列 score 为 $g_i$，沿 $\eta\sum_j w_jg_j$ 更新，一阶展开如下。共享参数使其他样本的梯度有机会抵消自身项。即使某个偏移量在期望中消失，它仍会影响有限批次的更新。

$$
\Delta\log\pi_\theta(y_i\mid x_i)\approx
\eta w_i\Vert g_i\Vert_2^2+\eta\sum_{j\ne i}w_j g_i^\top g_j.
$$

> [!WARNING]
> 对包含自身的均值做 detach 并不能创造统计独立性。同样，在本批样本上拟合最优基线适合做诊断，不能据此声称本批梯度无偏。

> [!NOTE]
> 二元奖励方差 $p(1-p)$ 在通过率为 0.5 时最大。对 $0<p<1$，按成败拆开序列 score $g$ 就能看出，有对比未必有学习方向。两组均值相同则梯度为零。若 $p=0$ 或 $1$，精确居中后每个样本都为零，错误的常数基线却仍可能留下噪声。

$$
\mathbb{E}[(R-p)g\mid x]=p(1-p)
\left(\mathbb{E}[g\mid x,R=1]-\mathbb{E}[g\mid x,R=0]\right).
$$

## 动手练习与自测

**[01_returns.py](../../../exercises/01_returns.py)** · [测试](../../../tests/test_01_returns.py) · [参考实现](../../../reference/01_returns.py)

`discounted_returns` 逐行倒扫无填充的 `[B,T]`。窗口末端未终止时，从 `[B]` 的 `bootstrap` 起算；遇到终止转移，保留当步奖励，丢掉后续累积量。返回值不带梯度。

**[02_response_log_probs.py](../../../exercises/02_response_log_probs.py)** · [测试](../../../tests/test_02_response_log_probs.py) · [参考实现](../../../reference/02_response_log_probs.py)

`response_log_probs` 按 token ID 对齐输出：第 `t-1` 列 logits 预测第 `t` 列。计入 EOS，首列、提示词、填充和空回答都应精确为零。先选有效预测，**再**做 log-softmax，避免未用位置的非有限值污染梯度。FP16/BF16 提升到 FP32，其他类型保持不变。

**[03_reinforce.py](../../../exercises/03_reinforce.py)** · [测试](../../../tests/test_03_reinforce.py) · [参考实现](../../../reference/03_reinforce.py)

`reinforce_loss` 用截断梯度的终局奖励减去外部标量，回答内有效对数概率求和，回答间求平均，不除以回答长度。`optimal_baseline` 返回无梯度的加权标量（score 全零时返回零）。`centered_gradients` 依次返回包含自身和留一的平均上升向量，均不带梯度；样本不足两个时抛出 `ValueError`。

**[04_reinforce_step.py](../../../exercises/04_reinforce_step.py)** · [测试](../../../tests/test_04_reinforce_step.py) · [参考实现](../../../reference/04_reinforce_step.py)

`reinforce_step` 要独立实现。每条无填充提示词连续重复 `G` 次。无梯度生成时，`T` 轮都对所有行调用 `torch.multinomial(probs, 1, generator=generator)`，包括已结束行。保留 EOS 0，屏蔽其后抽样。只对 `[B,G,T]` 调一次 `verify(ids, mask)`，广播原始分数，不减基线。冻结旧对数概率，完整拼接提示词与回答，做一次可求导的教师强制前向（`P-1+t` 预测回答下标 `t`）。两次 logits 均除以相同温度，概率、分数和损失用 FP32。

组大小或生成长度小于 1、温度非正或非有限、使用的分数非有限，都要在更新前抛出 `ValueError`。清梯度，对按回答平均的负目标反传，只更新一次。返回无梯度的 `ids`、布尔 `mask`、`old_log_probs`、`advantages`，形状均为 `[B,G,T]`（除 ID 外屏蔽位置归零），以及形状 `[1]` 的更新前 `losses`。

在仓库根目录针对练习实现运行：

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 1
POSTTRAINLAB_TARGET=exercises bash run-test 2
POSTTRAINLAB_TARGET=exercises bash run-test 3
POSTTRAINLAB_TARGET=exercises bash run-test 4
```

1. 基线若看到了当前 token，零均值证明的哪一步会失效？
2. 每份回答的 score 都除以各自长度，为什么会改变更新？

## 延伸阅读与导航

[Williams, REINFORCE](https://people.cs.umass.edu/~barto/courses/cs687/williams92simple.pdf) · [Greensmith et al., Variance Reduction](https://jmlr.csail.mit.edu/papers/volume5/greensmith04a/greensmith04a.pdf) · [RLOO, §2.3](https://arxiv.org/pdf/2402.14740)

[算法与出处](../../../ALGORITHMS.md)

[← 上一页](ch02_bellman.md) · [下一章 →](ch04_value_td_actor_critic.md)
