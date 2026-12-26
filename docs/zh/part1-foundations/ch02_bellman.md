**简体中文** · [English](../../en/part1-foundations/ch02_bellman.md) · [返回教程目录](../README.md) · [返回仓库主页](../../../README.md)

# 第 02 章 · Bellman 方程

## 本章导读与核心问题

不枚举所有结局，能算出一个前缀的价值吗？假如有人已经算好了每个前缀再多写一个 token 后的价值，我们只需看眼前这一步，把即时奖励和后续价值合起来。这就是一次 **Bellman 回推（backup）**。具体怎么合，取决于我们想评价现有策略，还是寻找最优策略。

## 直觉与图解

在 $s$，模型可以立即交卷拿 0.6 分，也可以继续，眼前得 0 分，到达 $u$ 后唯一的动作会拿 1 分并结束。设 $\gamma=0.9$，当前策略有 0.75 的概率立即交卷。

```text
s -- finish   (+0.6) -----------------> terminal
s -- continue (+0.0) --> u -- (+1.0) --> terminal
```

倒推得 $V^\pi(u)=1$，所以 $s$ 处两个选择分别值 $0.6$ 和 $0.9$。做**策略评估**，按原策略加权得 $0.75(0.6)+0.25(0.9)=0.675$；求**最优控制**，取较大值得 $0.9$。若从全零开始同步更新，第一轮最优回推只能得到 $V_1(s)=0.6$，第二轮才看得到从 $u$ 传回来的那一分。

## 核心数学与算法

### Bellman 期望方程

把回报的首项提出，余项令 $m=k-1$。此时还没求期望，等式对每条轨迹都成立：

$$
G_t=R_{t+1}+\gamma\sum_{m=0}^{T-t-2}\gamma^m R_{t+m+2}
=R_{t+1}+\gamma G_{t+1},\qquad G_T=0.
$$

固定 $(s,a)$ 后求期望。第一项变成 $r(s,a)$。第二项先按 $S_{t+1}=s'$ 分组：根据马尔可夫性，知道后继状态后，更早的历史不再改变后续回报的条件均值，因此组内均值是 $V^\pi(s')$。

$$
Q^\pi(s,a)=r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V^\pi(s').
$$

对**当前**动作取平均，得到状态价值方程；把后继价值按**下一个**动作展开，得到动作价值方程：

$$
V^\pi(s)=\sum_a\pi(a\mid s)\left[r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V^\pi(s')\right].
$$

$$
Q^\pi(s,a)=r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)\sum_b\pi(b\mid s')Q^\pi(s',b).
$$

生成文本时，选好 token 就确定了新前缀。若奖励也确定，只需对 token 抽样取平均：

$$
V^\pi(x,y_{<t})=\mathbb{E}_ {y_t\sim\pi(\cdot\mid x,y_{<t})}
[r_t+\gamma V^\pi(x,y_{\le t})].
$$

当 $\gamma=1$ 且中途没有奖励时，结算前的前缀价值构成鞅（martingale）：下一步预测可以大幅跳动，但条件均值等于当前预测。结算那一步要算上奖励，终止状态本身已没有剩余价值。

### 有限表格中的精确解

按策略对奖励和转移求平均。把终止状态写成零奖励的吸收态，那么 $P^\pi$ 每行之和都是 $\sum_a\pi(a\mid s)\cdot 1=1$。

$$
r^\pi(s)=\sum_a\pi(a\mid s)r(s,a),\qquad
P^\pi(s,s')=\sum_a\pi(a\mid s)P(s'\mid s,a).
$$

$$
V^\pi=r^\pi+\gamma P^\pi V^\pi
\quad\Longleftrightarrow\quad (I-\gamma P^\pi)V^\pi=r^\pi.
$$

为什么 $\gamma<1$ 时可逆？记 $M=\gamma P^\pi$。矩阵元素非负，最大绝对行和 $\Vert P^\pi\Vert_\infty=1$，故 $\Vert M^k\Vert_\infty\le\gamma^k$。展开乘积，中间各次幂正负抵消：

$$
(I-M)\sum_{k=0}^{N-1}M^k=I-M^N.
$$

级数绝对收敛，且 $M^N$ 趋于零。这样得到的 Neumann 级数还有直观含义：第 $k$ 项正是经过 $k$ 次转移后那一步的期望奖励折现值。

$$
V^\pi=(I-\gamma P^\pi)^{-1}r^\pi
=\sum_{k=0}^\infty(\gamma P^\pi)^k r^\pi.
$$

### 最优性与不动点

在有限折扣 MDP 中，记所有策略能达到的最大价值为 $V^{\star},Q^{\star}$。任何策略的平均都满足 $V^\pi(s)\le\max_a Q^\pi(s,a)\le\max_a Q^{\star}(s,a)$。反过来，第一步选使 $Q^{\star}$ 最大的动作，往后遵循最优策略，就能达到这个上界。因此 $V^{\star}(s)=\max_a Q^{\star}(s,a)$。代回一步展开式，得到两条最优方程：

$$
V^{\star}(s)=\max_a\left[r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V^{\star}(s')\right].
$$

$$
Q^{\star}(s,a)=r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)\max_b Q^{\star}(s',b).
$$

注意最大值的位置：下一步可以看见后继状态后再选动作。为方便迭代，定义 $F_V(s,a)=r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V(s')$。对任意候选价值表，两个 Bellman 算子分别为

$$
(\mathcal{T}^\pi V)(s)=\sum_a\pi(a\mid s)F_V(s,a),\qquad
(\mathcal{T}^{\star} V)(s)=\max_a F_V(s,a).
$$

**压缩性证明。** 令 $d=\Vert U-V\Vert_\infty=\max_s|U(s)-V(s)|$。两表相减时即时奖励抵消，概率加权平均不会放大最大误差，因此逐项有 $|F_U-F_V|\le\gamma d$。再做一次平均仍满足上界。即使最优动作发生切换，取最大也不会放大误差：先写 $f(a)\le\max_b g(b)+\max_b|f(b)-g(b)|$，左边取最大，再交换 $f,g$，即得

$$
|\max_a f(a)-\max_a g(a)|\le\max_a|f(a)-g(a)|.
$$

于是两个算子都满足 $\Vert\mathcal{T}U-\mathcal{T}V\Vert_\infty\le\gamma d$。有限维表格空间完备，当 $\gamma<1$ 时，由 Banach 不动点定理，各自存在唯一解 $W$（即 $V^\pi$ 或 $V^{\star}$）。每轮同步更新都和 $\mathcal{T}W=W$ 比较，反复代入就有：

$$
\Vert V_k-W\Vert_\infty\le\gamma\Vert V_{k-1}-W\Vert_\infty
\le\gamma^k\Vert V_0-W\Vert_\infty.
$$

**价值迭代（Value Iteration）**，采用同步更新，容差为正：

```text
V = zeros(states)
repeat:
    for s in nonterminal_states:
        new[s] = max_a F_V(s, a)
    new[terminal_states] = 0
    change = max_s abs(new[s] - V[s])
    V = copy(new)
until change < tolerance
for s in nonterminal_states:
    policy[s] = argmax_a F_V(s, a)
return V, policy
```

## 常见陷阱与工程洞察

> [!WARNING]
> $\gamma=1$ 时，上面的严格压缩性不再成立。有长度上限的前缀树可以固定终点值，再逐层倒推，每层都由下一层唯一确定。不要在折扣为 1 时直接对包含吸收态的完整系统求逆。

> [!NOTE]
> 设状态数为 $n$、动作数为 $m$，稠密线性求解约需 $O(n^3)$，稠密扫描一轮需 $O(n^2m)$。即使拼接转移很便宜，单个提示词也可能展开成 $|\mathcal{V}|^T$ 条长度为 $T$ 的序列。采样和价值函数近似让我们不必存整棵树。

## 动手练习与自测

本章只需阅读。把开头的折扣改成 $\gamma=0.5$，分别尝试同步更新和先原地更新 $u$。

1. 折扣取多少时两个动作恰好打平？
2. 既然前缀价值是鞅，为何某个 token 仍能提高价值？

## 延伸阅读与导航

[Sutton & Barto, Ch. 3–4](https://www.andrew.cmu.edu/course/10-703/textbook/BartoSutton.pdf)

[算法与出处](../../../ALGORITHMS.md)

[← 上一页](ch01_fundamentals.md) · [下一章 →](ch03_policy_gradient_baselines.md)
