**简体中文** · [English](../../en/part3-agentic-rl/ch24_agentic_vapo_vineppo.md) · [返回教程目录](../README.md) · [返回仓库主页](../../../README.md)

# 第 24 章 · 轮次级价值估计：VAPO 与 VinePPO

## 本章导读与核心问题

一次诊断没有即时奖励，却定位到了出错的那一行。**现在离成功近了多少？** 如果很少重访同一状态，可以预测一轮动作前后的价值，也可以从两个边界分别续跑来测量价值。这两种方法都保留原来的终局目标。直接给诊断发奖金，则改变了智能体想要最大化的量。

## 直觉与图解

看一次不打折的三轮修复。图中的价值是 critic 在每轮动作**之前**的预测，最后一个节点是真正的终止状态。

```mermaid
flowchart LR
  A["诊断前：0.2"] -->|"定位缺陷，r = 0"| B["编辑前：0.6"]
  B -->|"冒险修改，r = 0"| C["测试前：0.5"]
  C -->|"通过，r = 1"| D["终止：0"]
```

单步预测误差依次为 $0.4,-0.1,0.5$。修改后胜算看似下降，最终却通过了测试。最后这个好消息该往前传多远？取 $\lambda=0.5$，编辑轮得到 $-0.1+0.5(0.5)=0.15$，诊断轮得到 $0.4+0.5(0.15)=0.475$。这样既能修正 critic 的局部判断，也不必给每轮同一个分数。

## 核心数学与算法

### Turn-Level GAE：两种不同的停止条件

记 $V_k=V_\phi(h_k)$ 为未来折扣回报的估计。对完整的一局，令 $V_{T+1}=0$，由时序差分残差构造优势：

$$
\delta_k=r_k+\gamma V_{k+1}-V_k,\qquad
\hat{A}_ {k}(\lambda)=\sum_{\ell=0}^{T-k}(\gamma\lambda)^\ell\delta_{k+\ell}
=\delta_k+\gamma\lambda\hat{A}_{k+1}(\lambda).
$$

$\lambda=0$ 时只向前看一步来做 bootstrap。方差通常较低，但若 critic 总在某个动作后高估价值，就会误导 actor。取 $\lambda=1$，记 $G_k=\sum_{\ell=0}^{T-k}\gamma^\ell r_{k+\ell}$，把正号价值项的下标往后移一位：

$$
\hat{A}_ {k}(1)=G_k+\sum_{m=1}^{T-k+1}\gamma^m V_{k+m}
-\sum_{m=0}^{T-k}\gamma^m V_{k+m}
=G_k+\gamma^{T-k+1}V_{T+1}-V_k.
$$

中间预测恰好逐项抵消。真正终止时只剩 $G_k-V_k$（上例诊断轮为 0.8）。即使基线不准，只要它**固定且不依赖当前动作**，由于 $\mathbb{E}[\nabla_\theta\log\pi_\theta(a\mid h)\mid h]=0$，它对同策略对数梯度的期望贡献仍为零。无偏说的是梯度，不代表价值预测准确，长轨迹的 Monte Carlo 噪声也还在。

训练数据的一行未必是一局。用 $b_k$ 控制能否借用下一状态的价值，用 $c_k$ 控制能否把下一条残差传回来。下一状态要取重置前实际看到的观测：

$$
\hat{A}_ {k}=r_k+\gamma b_k V_k^{\mathrm{next}}-V_k+\gamma\lambda c_k\hat{A}_{k+1},
\qquad Y_k=V_k+\hat{A}_k.
$$

| 边界 | $b_k$ | $c_k$ | 原因 |
|---|---:|---:|---|
| 普通轮次 | 1 | 1 | 同一轨迹继续 |
| 真正终止 | 0 | 0 | 已无未来奖励 |
| 时间上限截断 | 1 | 0 | 未来仍有价值，下一条却可能已重置 |
| 非终止窗口末端 | 1 | 0 | 窗口内没有下一条残差 |

### VAPO：先训练预测器，再让它指导策略

冻结 $\pi_0$，收集完整轨迹，在第一次更新 actor 前先用真实回报拟合 critic。否则，两个未经训练的预测之间的随机跳动也会被当作进展。接着用 **Decoupled GAE** 让两条递推各司其职：

$$
\lambda_{\mathrm{critic}}=1,\quad
\mathcal{L}_ {\mathrm{critic}}(\phi)=\frac{1}{2}\mathbb{E}\left[\sum_{k=1}^T(V_\phi(h_k)-G_k)^2\right],
\qquad \hat{A}_ {k}^{\mathrm{actor}}=\hat{A}_ {k}(\lambda_{\mathrm{actor}}).
$$

完整轨迹中，终局奖励传到 critic 目标时只有 $\gamma$ 折扣，不再受 $\lambda$ 额外衰减。actor 则可随长度调整 $\lambda_{\mathrm{actor}}<1$，缩短递推以控制方差。上例第一轮的 critic 目标是 1，不是 $0.2+0.475$。把 0.475 只广播给第一轮的动作 token，不给工具返回的日志。

### VinePPO：用 Monte Carlo Branch Value 实测价值

恢复边界状态 $s$，用同一旧策略 $\pi$ 和相同预算独立续跑 $K$ 次。取**全部**回报的均值，不挑最好的一条。由期望的线性性和条件协方差为零可得

$$
\hat{V}(s)=\frac{1}{K}\sum_{j=1}^K G^{(j)},\qquad
\mathbb{E}[\hat{V}(s)\mid s]=\frac{1}{K}\sum_j V^\pi(s)=V^\pi(s).
$$

$$
\mathrm{Var}(\hat{V}\mid s)
=\frac{K\sigma_s^2+\sum_{i\ne j}\mathrm{Cov}(G^{(i)},G^{(j)}\mid s)}{K^2}
=\frac{\sigma_s^2}{K}.
$$

二元回报下 $\sigma_s^2=p_s(1-p_s)\le1/4$。要把最坏情况下的标准误从 0.25 减半到 0.125，续跑次数就要从 4 增至 16。每个待估边界都要付出 $O(K)$ 次续跑的成本。

起点基线用独立于待评价动作的新分支估计。先给定下一状态求期望，就能把下一状态的样本均值换成真实价值：

$$
\mathbb{E}[r+\gamma\hat{V}(s')-\hat{V}(s)\mid s,a]
=\mathbb{E}[r+\gamma V^\pi(s')\mid s,a]-V^\pi(s)
=Q^\pi(s,a)-V^\pi(s).
$$

例如诊断前四次过一次，诊断后四次过三次，在零即时奖励、无折扣时估计增益为 0.5。若起点的**所有**分支都强制先做被评价的动作，测到的就成了 $Q^\pi(s,a)$，而非 $V^\pi(s)$。

### 过程奖励：改变计分规则

$$
\tilde{r}_ {k}=r_k+\alpha_{\mathrm{PRM}}r_k^{\mathrm{proc}}(h_k,a_k,o_k).
$$

它同时改变回报和 TD 目标。若终点势能为零，势函数差 $\gamma\Phi(h_{k+1})-\Phi(h_k)$ 折扣求和后只留下固定的起点偏移。每调用一次测试就发奖金却不会抵消：不折扣时，六次重复调用各得 0.2，就能超过一次无奖金修复的 1 分。PRIME 从结果标签学习隐式过程信号，但学出的代理分数并不保证具有这种抵消性质。

## 常见陷阱与工程洞察

> [!WARNING]
> 恢复分支时要还原工作区文件、工具状态和剩余预算。快照恢复错了，增加分支只会让估计更集中在错误的价值附近。

> [!TIP]
> 用 $r=0$、$V=0.3$、下一价值 0.8、$\gamma=1$ 检查截断。截断时优势应为 0.5，终止时为 $-0.3$，都不该受下一局奖励影响。

## 动手练习与自测

[37_agentic_values.py](../../../exercises/37_agentic_values.py) · [测试](../../../tests/test_37_agentic_values.py) · [参考实现](../../../reference/37_agentic_values.py)

- 37a `turn_gae`：倒序扫描无填充的 `[B,T]` 窗口，依次返回脱离计算图的优势与 lambda-return 目标。用 `next_values`，不要平移 `values`。
- 37b `vine_prefix_values`：把 `[B,S]` 有效回报归约为脱离计算图的 `[B]` 均值。每个前缀至少有一条有效续跑。
- 37c `split_actor_critic_targets`：用传入的 `actor_lam` 算 actor 优势，用 1 算 critic 目标，两者均脱离计算图，沿用两种边界规则。本题不实现自适应调度或价值预训练。

```bash
bash run-test 37
```

1. 非终止窗口末端做望远镜求和，哪一项不会消失？为什么？
2. 若分支共用完全相同的随机抽样，$1/K$ 推导在哪一步失效？

## 延伸阅读与导航

[VAPO](https://arxiv.org/abs/2504.05118) · [VinePPO](https://arxiv.org/abs/2410.01679) · [PRIME](https://arxiv.org/abs/2502.01456)

[算法索引](../../../ALGORITHMS.md) · [上一章 (23)](ch23_agentic_tree_gigpo.md) · [下一章 (25)](ch25_agentic_replay_hybrid.md)
