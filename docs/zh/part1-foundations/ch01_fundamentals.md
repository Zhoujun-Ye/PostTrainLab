**简体中文** · [English](../../en/part1-foundations/ch01_fundamentals.md) · [返回教程目录](../README.md) · [返回仓库主页](../../../README.md)

# 第 01 章 · 强化学习基础

## 本章导读与核心问题

一段代码通过了所有测试。功劳该记在循环边界、变量名，还是最后一个换行符上？验证器能告诉我们**整份答案得了几分**，却不会逐个标出应该改写的 token。这就是信用分配（Credit Assignment）问题。

预训练在大规模语料上预测下一个 token，监督微调（SFT）则沿着精选示范的前缀学习。到了 on-policy 强化学习（RL），模型自己决定会走到哪些前缀。即使示范里没有某种解法，只要验证器认可，它就能得分。要评价其中一步，先得知道**按当前策略，从这个前缀出发通常能得几分**。

## 直觉与图解

假设只在结尾给分，通过得 1，失败得 0，不折扣。在某个前缀，模型有两条解题路径可选。先强制选定第一个 token，再交给同一个模型续写很多次：

```text
prefix s
  +-- a  (p = 0.75) -->  8 passes / 10 continuations
  +-- b  (p = 0.25) -->  4 passes / 10 continuations
```

用频率估计成功率。抽样前，成功率是 $0.75(0.8)+0.25(0.4)=0.7$。选 $a$ 比平常高 $0.1$，选 $b$ 则低 $0.3$。可这一次选了 $b$ 也可能碰巧通过，此时实际回报是 1，和这条分支平均能拿到的 0.4 要分开看。

## 核心数学与算法

### 一步交互里有什么

马尔可夫决策过程（MDP）写成 $\mathcal{M}=(\mathcal{S},\mathcal{A},P,r,\gamma)$。第 $t$ 步，平稳策略按 $\pi(\cdot\mid S_t)$ 从动作空间 $\mathcal{A}$ 抽取 $A_t$。环境给出标量奖励 $R_{t+1}$ 和状态空间 $\mathcal{S}$ 中的新状态。把动作前、截至 $S_t$ 的历史记作 $H_t$，预测转移只需当前状态和动作：

$$
\mathbb{P}(S_{t+1}=s'\mid H_t,A_t)=P(s'\mid S_t,A_t),
\qquad r(s,a)=\mathbb{E}[R_{t+1}\mid S_t=s,A_t=a].
$$

给定初始分布 $\rho_0$ 和策略，就能采一条轨迹（rollout）。对语言模型，提示词 $x\sim\mathcal{D}$，状态是当前完整文本，动作空间是词表 $\mathcal{V}$。结尾可由奖励模型（RLHF）或验证器（RLVR）打分，中间奖励常为零，也可以加入逐 token 的 KL 惩罚。

```text
s = sample(prompt_distribution)
for i = 1 ... max_tokens:
    y = sample(policy(s))
    next = append(s, y)
    done = (y == EOS or i == max_tokens)
    reward = token_reward(s, y)
    if done: reward += outcome(next)
    record(s, y, reward, next)
    if done: break
    s = next
```

若把整段回答打包成一个动作，就得到 Contextual Bandit：给一道题，抽一次答案，打一次分。逐 token 建模则保留了中间每个决策点。

### 一条轨迹出现的概率

只看状态和动作组成的路径 $\tau=(S_0,A_0,\ldots,A_{T-1},S_T)$，把奖励边缘化。先用概率链式法则交替展开动作与转移，再利用策略和环境的马尔可夫性消去更早的历史：

$$
p_\pi(\tau)=\rho_0(S_0)\prod_{t=0}^{T-1}
\mathbb{P}(A_t\mid H_t)\mathbb{P}(S_{t+1}\mid H_t,A_t)
$$

$$
=\rho_0(S_0)\prod_{t=0}^{T-1}\pi(A_t\mid S_t)P(S_{t+1}\mid S_t,A_t).
$$

**给定 token 后**，合法的拼接转移概率就是 1。让 token 从 1 编号，则 $A_{i-1}=y_i$，动作前的状态为 $S_{i-1}=(x,y_{<i})$。下式只有策略项依赖模型参数，这正是第 03 章求梯度的入口。

$$
p_\theta(x,y)=\rho_0(x)\prod_{i=1}^T\pi_\theta(y_i\mid x,y_{<i}).
$$

### 从即时奖励到长期价值

折扣因子（Discount Factor）$\gamma\in[0,1]$ 决定晚一步拿到的奖励现在值多少。回报（Return）从当前动作**之后**收到的奖励算起。奖励为 $(0,0,1)$，取 $\gamma=0.9$，各步回报就是 $(0.81,0.9,1)$。

$$
G_t=\sum_{k=0}^{T-t-1}\gamma^k R_{t+k+1}.
$$

若 $|R_k|\le R_{\max}$，无限时域下取 $\gamma<1$，用等比级数就能保证绝对收敛：

$$
|G_t|\le\sum_{k=0}^\infty\gamma^k |R_{t+k+1}|
\le R_{\max}\lim_{N\to\infty}\frac{1-\gamma^N}{1-\gamma}
=\frac{R_{\max}}{1-\gamma}.
$$

若 $T\le T_{\max}$，即使 $\gamma=1$，上界也只有 $(T_{\max}-t)R_{\max}$。接着对可能的未来取平均，区别在于是否已经指定当前动作：

$$
V^\pi(s)=\mathbb{E}_ {\pi}[G_t\mid S_t=s],\qquad
Q^\pi(s,a)=\mathbb{E}_\pi[G_t\mid S_t=s,A_t=a].
$$

先按动作分组求均值，再按动作概率加权（全期望公式），就回到了做选择之前的预测。减去这份预测，便得到优势（Advantage）：

$$
V^\pi(s)=\sum_a\pi(a\mid s)Q^\pi(s,a),\qquad A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s).
$$

$$
\sum_a\pi(a\mid s)A^\pi(s,a)=V^\pi(s)-V^\pi(s)\sum_a\pi(a\mid s)=0.
$$

这就解释了上例中不对称的增减幅度：$0.75(0.1)+0.25(-0.3)=0$。这样居中以后，比的是同一道题上不同选择的得失，而非难题和简单题的原始通过率。

## 常见陷阱与工程洞察

> [!WARNING]
> 折扣会改变目标。若只有终局奖励，第一步看到的是 $\gamma^{T-1}R_T$。即便验证器给两份正确答案打同样的分，较小的折扣因子也可能让策略偏爱短答案。

> [!TIP]
> 在 token 记号里，$r_i$ 跟着 $y_i$，正如 $R_i$ 跟着 $A_{i-1}$。采到的 EOS 也算动作。采集器中途暂停和任务规定到达长度上限就结束，是两种不同的边界。

## 动手练习与自测

本章只需阅读。把树上两条分支改成等概率，先别看某次抽样结果，重新算一遍父节点的价值。

1. 拼接转移是确定的，为什么整段回答仍会不同？
2. 若两条分支的成功率都提高 0.1，各自的 Advantage 会变吗？

## 延伸阅读与导航

[Sutton & Barto, Ch. 3](https://www.andrew.cmu.edu/course/10-703/textbook/BartoSutton.pdf) · [InstructGPT, §3](https://arxiv.org/pdf/2203.02155)

[算法与出处](../../../ALGORITHMS.md)

[← 上一页](../README.md) · [下一章 →](ch02_bellman.md)
