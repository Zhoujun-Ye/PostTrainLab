**简体中文** · [English](../../en/part1-foundations/ch05_nstep_gae.md) · [返回教程目录](../README.md) · [返回仓库主页](../../../README.md)

# 第 05 章 · 多步回报与 GAE

## 本章导读与核心问题

一步 TD 只看一个 token 就把未来交给 Critic；蒙特卡洛则等整份答案写完。假如开头的价值预测还不准，采到的结局又很不稳定，怎么办？我们可以自己决定**沿样本走多远，再切回预测**。广义优势估计（Generalized Advantage Estimation，GAE）只需一次倒扫，就能综合许多种选择。

## 直觉与图解

沿用第 04 章的回答，奖励为 $(0,0,1)$，前缀价值为 $(0.4,0.7,0.6,0)$，$\gamma=1$。从第一个 token 出发，停在三个不同位置，算出的结果也不同：

```text
horizon     observed rewards    bootstrap    return    advantage
1           0                    0.7          0.7        0.3
2           0 + 0                0.6          0.6        0.2
3 or more   0 + 0 + 1            0            1.0        0.6
```

取 $\lambda=0.5$，一步的权重为 0.5，两步为 0.25，**剩下的全部权重** 0.25 都归完整回报。混合优势为 $0.5(0.3)+0.25(0.2)+0.25(0.6)=0.35$，加回起点预测，价值目标就是 $0.35+0.4=0.75$。

还有条捷径。把上一章的 TD Error $(0.3,-0.1,0.4)$ 从右向左读：

```text
A[3] =  0.4
A[2] = -0.1 + 0.5 * 0.4 = 0.1
A[1] =  0.3 + 0.5 * 0.1 = 0.35
```

两种算法完全一致。要看清原因，先看中间价值如何抵消，再数一数每项残差究竟在哪些步长里出现。

## 核心数学与算法

### 1. 多步优势只剩首尾两个价值项

记第 $t$ 个 token 之前的预测为 $V_t=V_\phi(S_t)$。对长度为 $T$ 的完整回合，超过 $T$ 的奖励和价值都补零。给定整数 $n\ge1$，先看 $n$ 个奖励，把余下预测折现 $n$ 步，再减去起点价值：

$$
G_t^{(n)}=\sum_{k=0}^{n-1}\gamma^k r_{t+k}+\gamma^n V_{t+n},
\qquad \hat{A}_t^{(n)}=G_t^{(n)}-V_t.
$$

设 $\delta_t^V=r_t+\gamma V_{t+1}-V_t$。先展开两步，第一项里的正 $\gamma V_{t+1}$ 会和第二项里的负项抵消：

$$
\delta_t^V+\gamma\delta_{t+1}^V
=r_t+\gamma V_{t+1}-V_t+\gamma r_{t+1}+\gamma^2 V_{t+2}-\gamma V_{t+1}.
$$

推广到 $n$ 步，把正的价值项下标平移一位，从 1 到 $n-1$ 的各项就都出现了一正一负两次：

$$
\sum_{\ell=0}^{n-1}\gamma^\ell\delta_{t+\ell}^V
=\sum_{\ell=0}^{n-1}\gamma^\ell r_{t+\ell}
+\sum_{j=1}^n\gamma^j V_{t+j}-\sum_{j=0}^{n-1}\gamma^j V_{t+j}
=G_t^{(n)}-V_t.
$$

这就是望远镜求和。取 $n=1$ 得到 TD(0) 的误差，取 $n\ge T-t+1$ 得到 $G_t-V_t$。若时域无限但价值有界且 $\gamma<1$，随着 $n$ 增大，$\gamma^n V_{t+n}$ 同样趋于零。

### 2. 从混合步长到累加残差

取 $0\le\lambda<1$，令 $w_n=(1-\lambda)\lambda^{n-1}$。这组几何权重之和为 1。把上面的望远镜恒等式代入 GAE 的定义：

$$
\hat{A}_ {t}^{\mathrm{GAE}}=\sum_{n=1}^\infty w_n\hat{A}_ {t}^{(n)}
=\sum_{n=1}^\infty w_n\sum_{\ell=0}^{n-1}\gamma^\ell\delta_{t+\ell}^V.
$$

隔了 $\ell$ 步的残差，只有在 $n\ge\ell+1$ 时才会出现。它拿到的总权重，正是步长足以走到这里的概率：

$$
\sum_{n=\ell+1}^\infty w_n=(1-\lambda)\lambda^\ell\sum_{j=0}^\infty\lambda^j
=\lambda^\ell.
$$

奖励与价值有界时，残差绝对值有上界 $C$。若 $\gamma\lambda<1$，所有贡献的绝对值之和不超过 $C/(1-\gamma\lambda)$，因此可以交换求和次序。完整有限回合的残差到 $T$ 就结束。于是

$$
\hat{A}_ {t}^{\mathrm{GAE}}=\sum_{\ell=0}^\infty(\gamma\lambda)^\ell\delta_{t+\ell}^V.
$$

提出滞后为零的项，把剩余部分平移一位，就得到完整回答上的倒序递推：

$$
\hat{A}_ {t}=\delta_t^V+\gamma\lambda\hat{A}_ {t+1},
\qquad \hat{A}_{T+1}=0.
$$

$\lambda=0$ 只保留当步 TD 误差。$\lambda=1$ 要取极限或直接用有限递推，不能硬代进几何权重公式。完整回合上，逐项抵消后得到 MC 优势。

### 3. 哪些 Critic 误差会让策略梯度有偏

固定 $(S_t,A_t)=(s,a)$，记 $e(s)=V_\phi(s)-V^\pi(s)$。将真实回报展开 $n$ 步。根据马尔可夫性，给定 $S_{t+n}$ 后，余下回报的均值就是 $V^\pi(S_{t+n})$。因此

$$
Q^\pi(s,a)=\mathbb{E}_ {\pi}\left[
\sum_{k=0}^{n-1}\gamma^k r_{t+k}+\gamma^n V^\pi(S_{t+n})\mid s,a\right].
$$

把首尾的精确价值都换成 $V^\pi+e$，只多出两项误差。记条件优势偏差为 $B_n$：

$$
B_n=\mathbb{E}_ {\pi}[\hat{A}_ {t}^{(n)}\mid s,a]-A^\pi(s,a)
=\gamma^n\mathbb{E}_ {\pi}[e(S_{t+n})\mid s,a]-e(s).
$$

再对步长取加权平均。起点误差每个步长都有，因此总权重仍为 1：

$$
B_{\mathrm{GAE}}=(1-\lambda)\sum_{n=1}^\infty
\lambda^{n-1}\gamma^n\mathbb{E}_ {\pi}[e(S_{t+n})\mid s,a]-e(s).
$$

现在乘上 $g_t=\nabla_\theta\log\pi_\theta(A_t\mid S_t)$ 再求平均。由第 03 章可知 $\mathbb{E}[g_t e(S_t)]=0$。对单步 score 项，先不计时间位置的外层折扣，剩余梯度偏差为

$$
\mathbb{E}_ {\pi}[g_t(\hat{A}_ {t}-A^\pi(S_t,A_t))]
=\mathbb{E}_ {\pi}\left[g_t(1-\lambda)\sum_{n=1}^\infty
\lambda^{n-1}\gamma^n e(S_{t+n})\right].
$$

这里要分清两件事。即使用 MC，不准的起点预测仍会平移**优势估计**，却不会让期望**策略梯度**有偏。若 Critic 精确，任何 $\lambda$ 下尾项都为零。完整有限轨迹上，非终止误差只有有限项，所以 $\lambda\to1$ 时尾项同样消失。

### 4. 还原 Critic 的 λ-return

每个步长都减去了同一个 $V_t$。权重之和为 1，因此把它加回**未经缩放**的优势，恰好得到加权回报：

$$
Y_t=\hat{A}_ {t}+V_t=\sum_{n=1}^\infty w_n G_t^{(n)}=G_t^\lambda.
$$

代入优势递推，消去 $-V_t+V_t$，再把 $\hat{A}_ {t+1}$ 换成 $Y_{t+1}-V_{t+1}$：

$$
Y_t=r_t+\gamma V_{t+1}+\gamma\lambda(Y_{t+1}-V_{t+1})
=r_t+\gamma[(1-\lambda)V_{t+1}+\lambda Y_{t+1}].
$$

Critic 在下一步预测与下一步目标之间加权，再拟合 $L_V=\frac{1}{2}(V_\phi(S_t)-\mathrm{sg}[Y_t])^2$。只要 $\gamma\lambda>0$，终局反馈就能在一次倒扫中传到第一个 token，不必等每一层都单独更新一次 Critic。

### 5. 在采样窗口内倒扫

下面改用从 0 开始的数组下标，逐行独立计算，全程不追踪梯度。多出的一列价值用于预测窗口之后的回报。即便这个值非零，窗口外也没有可用的**采样残差**。

```text
for each row:
    carry = 0
    for t = T-1 ... 0:
        if terminated[t]:
            next_v = 0
            carry = 0
        else:
            next_v = values[t+1]
        delta = rewards[t] + gamma * next_v - values[t]
        carry = delta + gamma * lam * carry
        advantages[t] = carry
        value_targets[t] = carry + values[t]
return advantages, value_targets
```

每行耗时 $O(T)$，除输出外只需常数空间。想独立核对，可以从每个起点显式累加至多 $n$ 个奖励。遇到终止奖励就收手，否则即使窗口提前用完，也要加上第一个未继续采样的状态价值并折现。

## 常见陷阱与工程洞察

> [!WARNING]
> **窗口结束不等于回合终止。** 末步奖励为 0，当前价值 0.4，下一价值 0.7，$\gamma=1$。若只是窗口结束，优势为 0.3、目标为 0.7；若真正终止，则分别为 $-0.4$ 和 0。终止时要同时切断自举和后续残差，不能抹掉即时奖励。窗口未终止时，即使 $\lambda=1$ 也可能保留自举偏差。

> [!NOTE]
> $\gamma$ 折扣真实奖励，改变优化目标；$\lambda$ 调节估计器。减小后者会削弱远处残差，通常能减少采样波动，但更依赖近处预测。即使 $\gamma\lambda$ 相同，优势也未必相同，因为每个 TD Error 内部还用到了 $\gamma$。

> [!TIP]
> 先构造 Critic 目标，再考虑 Actor 侧的标准化。若顺序颠倒，加回旧价值也无法还原原始奖励尺度下的 λ-return。

## 动手练习与自测

**[05_gae.py](../../../exercises/05_gae.py)** · [测试](../../../tests/test_05_gae.py) · [参考实现](../../../reference/05_gae.py)

`gae(rewards, values, terminated, gamma, lam)` 返回无梯度的 `(advantages, value_targets)`，均为 `[B,T]`。奖励和终止标记是 `[B,T]`，价值是 `[B,T+1]`。两个系数都在 `[0,1]` 内。题中没有填充或窗口内的时间上限截断；不要跨行混合或标准化。开头例子的目标应为 `[0.75, 0.8, 1.0]`。

`n_step_returns(rewards, values, terminated, gamma, n)` 返回一个无梯度的 `[B,T]` 张量。`n < 1` 时抛出 `ValueError`。先比较 `n=1` 与 `lam=0` 的目标，再比较 `n>=T` 与 `lam=1` 的目标，别漏掉末尾未终止的窗口。在仓库根目录测试练习实现：

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 5
```

1. 还剩三步时，为什么完整回报的权重是 $\lambda^2$ 而非 $(1-\lambda)\lambda^2$？
2. 采样窗口提前结束时，哪一端的价值误差可能留在期望策略梯度中？

## 延伸阅读与导航

[Schulman et al., GAE, §3](https://arxiv.org/pdf/1506.02438) · [Sutton & Barto, §7.1 and Ch. 12](https://www.andrew.cmu.edu/course/10-703/textbook/BartoSutton.pdf)

[算法与出处](../../../ALGORITHMS.md)

[← 上一页](ch04_value_td_actor_critic.md) · [下一章 →](../part2-post-training/ch06_sft_midtraining.md)
