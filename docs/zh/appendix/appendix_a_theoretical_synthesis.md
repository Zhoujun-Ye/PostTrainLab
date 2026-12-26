**简体中文** · [English](../../en/appendix/appendix_a_theoretical_synthesis.md) · [返回教程目录](../README.md) · [返回仓库主页](../../../README.md)

# 附录 A · 后训练目标与梯度的统一速查表

## 1. 本章导读与核心问题

两次训练记录的奖励和 KL 完全一样，一次还在提高某个稀有 token 的概率，另一次却已停止更新它。先别看算法名，问三个问题：**谁采的数据？靠什么区分动作？哪些量还在接收梯度？** 本附录给出两条核查路径：追踪每个 token 的分数函数系数，再用小词表核对 KL 梯度。

## 2. 直觉与图解

```mermaid
flowchart LR
    D["数据：当前策略、旧策略或教师"] --> M["掩码：哪些 token 是动作？"]
    M --> A["信用：回报、评论家、同组样本或教师"]
    A --> W["权重：归约、比率和裁剪门"]
    W --> G["Actor 梯度"]
    K["独立 KL 损失：检查梯度截断位置"] --> G
```

设两条回复长度为 2 和 8，优势相同、比率为 1、裁剪门都开启。按回复平均时，短回复每个 token 权重为 $1/4$，长回复为 $1/16$。按 token 平均则全部为 $1/10$。即使奖励一点没变，短长回复的单 token 相对权重已经从四倍变成一倍。这里比较的是系数，不是梯度范数。

### 十二种 Actor 更新一览

下面两表配合阅读。$G$ 是轨迹数，$L_i$ 是动作数，$N=\sum_i L_i$，$Z$ 是选定的归一化常数。省略 token 比率 $r$、序列几何平均比率 $s$ 和方向门 $C$ 的下标。记 $D_i=R_i-\bar{R}$，非同分组中 $H_i=D_i/\hat{\sigma}_R$。各行均屏蔽非动作位置。

| 方法 | 数据与信用分配 | 每动作权重 | 裁剪与正则 |
|---|---|---|---|
| REINFORCE | 新鲜回报 $G_{i,t}-b(s_{i,t})$ | $1/G$ | 无裁剪；正则可选 |
| Actor-Critic / GAE | 当前策略下由 $V_\phi$ 构造的 TD 迹 | $1/G$ | 无裁剪；熵可选 |
| PPO | 旧策略轨迹，逐 token GAE | $rC(r)/N$ | 对称 token 门；KL 放奖励或损失 |
| GRPO | 同题结果 $H_i$ | $rC(r)/(G L_i)$ | 对称 token 门；直接加 $k_3$ 惩罚 |
| DAPO | 动态筛选混合组，$H_i$ | $rC(r)/N$ | 上界更宽；无参考 KL |
| Dr. GRPO | 同题结果 $D_i$ | $rC(r)/(G L_{\max})$ | 对称 token 门；可选 $k_3$ |
| GSPO | 组内优势 $\hat{A}_i$ | $sC(s)/(G L_i)$ | 序列门；可选 $k_3$ |
| CISPO | 组内优势 $\hat{A}_i$ | $\mathrm{sg}[\mathrm{clip}(r,l,h)]/Z$ | 权重限幅，不硬截断；可选 $k_3$ |
| OPD | 学生前缀，$\log\pi_{\mathrm{teacher}}-\log\pi_\theta$ | 新鲜或裁剪后的学生权重 | token 规则；隐式反向 KL |
| MT-GRPO / MT-GSPO | 整局优势跨轮共享 | 掩码后按 token $r$ 或轮次 $s_{i,k}$ 加权归约 | token 或轮次；可选 $k_3$ |
| Tree-GRPO | 分支 $v_b$ 对父节点 $u$：$\hat{V}(v_b)-\hat{V}(u)$ | 掩码后按分支 token 比率加权归约 | token 或轮次；可选 $k_3$ |
| GiGPO | 独立轨迹重访，$\hat{A}_ {i}^{\mathrm{ep}}+\omega\hat{A}_{i,k}^{\mathrm{step}}$ | 掩码后按 token 比率加权归约 | token 或轮次；可选 $k_3$ |

| 选择 | 得到什么 | 优先检查 |
|---|---|---|
| REINFORCE 与 GAE | 完整回报无自举误差；评论家可降方差 | 长时域噪声与小 $\lambda$ 下的估值偏差 |
| PPO 与 GRPO | 学习状态价值，或免评论家做同题比较 | 旧数据和裁剪偏差，或同分组、长度与难度权重 |
| DAPO 与 Dr. GRPO | 都去掉逐回复长度倒数；后者还去掉标准差缩放 | 筛选后的题目构成与固定分母下的梯度尺度 |
| GSPO 与 CISPO | 抑制孤立比率尖峰，或保留局部梯度 | 反向变化抵消，或没有硬信赖域截断 |
| OPD 与多轮结果信用 | 稠密 token 区分，或直接任务结果 | 教师差值噪声与无关轮次一起受奖 |
| Tree-GRPO 与 GiGPO | 可控分叉，或无需显式分叉 | 父基线包含自身导致收缩，或等价状态重访稀少 |

## 3. 核心数学与算法

### A. 从目标到 Score-Function Estimator

固定奖励和环境动力学，用 $\nabla P_\theta=P_\theta\nabla\log P_\theta$ 对轨迹概率求导。对数导数中只有策略因子有贡献。令历史 $h_{i,t}$ 包含观察，记 $g_{i,t}=\nabla_\theta\log\pi_\theta(z_{i,t}\mid h_{i,t})$。采样 Actor 的上升方向为

$$
\hat{g}(\theta)=\sum_{i=1}^G\sum_{t=1}^{|z_i|}
m_{i,t}\thinspace w_{i,t}(\theta)\thinspace\hat{A}_ {i,t}\thinspace g_{i,t}.
$$

这**已经是梯度**，不含评论家损失、独立正则项和全词表蒸馏。助手动作取 $m=1$，提示与工具输出取零。屏蔽的是分数函数项，不是上下文。要用梯度下降局部复现此方向，可以写 $-\sum m\thinspace\mathrm{sg}[w\hat{A}]\log\pi_\theta$，其中 $\mathrm{sg}$ 表示 Stop-Gradient。不要在推导 PPO 梯度前就把原目标中的活比率截断梯度。

**信用分配。** 固定状态时 $\mathbb{E}_\pi g=\nabla\sum_a\pi(a)=0$，所以减去与当前动作无关的基线不改变期望，但差基线可能增大方差。GAE 使用

$$
\delta_t=R_t+\gamma V_\phi(s_{t+1})-V_\phi(s_t),\qquad
\hat{A}_ {t}=\sum_{j\ge0}(\gamma\lambda)^j\delta_{t+j}.
$$

当 $\lambda=1$ 且真实终止时自举值为零，中间价值项相消，剩下回报减基线。较小的 $\lambda$ 会留下中间估值误差。独立同题采样时，恒有 $D_i=\frac{G-1}{G}(R_i-\bar{R}_{-i})$。固定 $G$，包含自身的中心化相对留一法只引入常数收缩；再除以组标准差就引入了**依赖样本**的缩放。

### B. Importance Ratio 与裁剪门

$$
r_{i,t}=\frac{\pi_\theta(z_{i,t}\mid h_{i,t})}{\pi_{\mathrm{old}}(z_{i,t}\mid h_{i,t})},\qquad
s_i=\exp\left(\frac{1}{L_i}\sum_t m_{i,t}\log r_{i,t}\right).
$$

固定 $A$，设边界 $l=1-\epsilon_{\mathrm{low}},h=1+\epsilon_{\mathrm{high}}$，最大化 $\min(rA,\mathrm{clip}(r,l,h)A)$。因 $\nabla r=rg$，除折点外梯度为 $rC(r)Ag$。仅在 $(A>0,r>h)$ 或 $(A<0,r<l)$ 时关门。

| $r=1.4$，边界 $[0.8,1.2]$ | PPO 归约前系数 | CISPO 归约前系数 |
|---|---|---|
| $A=+1$ | 0 | 1.2 |
| $A=-1$ | -1.4 | -1.2 |

GSPO 中 $\nabla s_i=(s_i/L_i)\sum_t m_{i,t}g_{i,t}$ 解释了长度因子。两个比率为 2 和 0.5 时 $s_i=1$，序列门看不到变化。单个比率只校正给定前缀下的动作，不校正前缀出现的频率。环境动力学一致且支持充分时，轨迹比率为 $\prod_t r_{i,t}^{m_{i,t}}$，**不是**几何平均。

### C. KL Taxonomy：两个方向，三种统计量

全程沿用练习 12 的记号：$p=\pi_\theta$ 是当前策略，$q$ 冻结，$u=q/p$，$d=\log p-\log q=-\log u$，$g=\nabla_\theta\log p$。假设共同正支持、前缀固定且样本新鲜。与 $r$ 相反，$u$ 把**当前策略放在分母**。表中列损失梯度，不是上升方向。

| 目标或统计量 | 期望值 | 对策略参数的梯度 |
|---|---|---|
| 前向 KL $F$ | $D_{\mathrm{KL}}(q \parallel p)$ | $-\mathbb{E}_q g$ |
| 反向 KL $B$ | $D_{\mathrm{KL}}(p \parallel q)$ | $\mathbb{E}_p[dg]$ |
| $k_1=d$ | $B$ | $0$ |
| $k_2=d^2/2$ | $\mathbb{E}_p[d^2]/2$ | $\mathbb{E}_p[dg]$ |
| $k_3=u-1+d$ | $B$ | $\mathbb{E}_p[(1-u)g]=\nabla F$ |

前两行对精确散度求导，后三行则**固定采样权重**后对统计量求导再平均。它们不是三种新散度。$k_1$ 可以为负；$k_2$ 非负，但数值上只是局部近似，因为 $e^{-d}-1+d=d^2/2+O(d^3)$。

**推导前两行。** $F=\sum q\log q-\sum q\log p$ 的第一项是常数。对 $B=\sum p d$ 使用乘积法则：

$$
\nabla F=-\sum_y q(y)g(y),\qquad
\nabla B=\sum_y p(y)d(y)g(y)+\sum_y p(y)g(y)=\mathbb{E}_p[dg].
$$

前向 KL 惩罚漏掉目标质量（SFT、RFT）；反向 KL 惩罚在目标概率极低处放置质量（RLHF 正则、OPD）。容量不受限时两者都在 $p=q$ 取最小。覆盖模式和追逐模式描述的是受约束时的倾向，并非 Pass@k 保证。

**最后一行为什么换了方向？** 由 $\log u\le u-1$ 得 $k_3\ge0$。由 $\mathbb{E}_p u=\sum q=1$ 得期望值为 $B$。但 $\nabla u=-ug$ 且 $\nabla d=g$，所以

$$
\nabla\sum_y\mathrm{sg}[p(y)]k_3(y)
=\mathbb{E}_p[(1-u)g]=\mathbb{E}_p g-\mathbb{E}_q g=\nabla F.
$$

去掉 detach，缺失的分数函数项 $\mathbb{E}_p[k_3 g]$ 就会回来，恢复 $\nabla B$。另一条路是把 $\log q-\log p$ 放进冻结奖励，把上升代理目标取负用于最小化：

$$
L_{\mathrm{reward}}=-\sum_y\mathrm{sg}[p(y)]\mathrm{sg}[-d(y)]\log p(y),
\qquad \nabla L_{\mathrm{reward}}=\mathbb{E}_p[dg]=\nabla B.
$$

它的标量不必等于 $B$。取 $p=(0.8,0.2)$、$q=(0.5,0.5)$，第一个 logit 的前向梯度为 $p_1-q_1=0.3$，反向梯度为 $0.8\cdot0.2\log4\approx0.222$。固定样本直接加 $k_3$ 得前者，奖励塑形得后者。

## 4. 常见陷阱与工程洞察

> [!WARNING]
> 旧样本把外层 $p$ 换成了行为分布。此时不能照搬 $\mathbb{E}_p g=0$，也不能直接把 $p$ 与 $q/p$ 约掉。裁剪后的动作比率无法恢复完整前缀分布。实际 KL 和分符号裁剪率要分开测。

> [!TIP]
> 面对全败组，在共享前缀处分叉并固定剩余预算。若结果不同，可改进信用分配；若分支全败，先检查续写策略和验证器。终局同分不代表教师反馈相同。

> [!NOTE]
> 前向 KL 无法凭空补出缺失的示范。无正则 RLVR 优化的是期望奖励，不是模仿教师。裁剪门关闭只会挡住一个局部项，其他 token 仍能改变共享参数。

## 5. 动手练习与自测

回顾练习12 · [12_kl_gradients.py](../../../exercises/12_kl_gradients.py) · [测试](../../../tests/test_12_kl_gradients.py) · [参考实现](../../../reference/12_kl_gradients.py)

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 12
POSTTRAINLAB_TARGET=reference bash run-test 12
```

用有限、适中的 `[B,V]` logits 枚举所有 token。用 log-softmax，先沿词表求和，再对批次取平均。`kl_objectives` 按前向、反向、采样 $k_3$ 的顺序返回。参考策略始终冻结；第三项只 detach 采样概率，不要切断 $u$ 内的 $p$。这里不需要蒙特卡洛采样。

在 `reward_kl_surrogate` 中同时冻结采样权重与奖励，仅最后的对数概率保留梯度。用新计算图和 `torch.autograd.grad` 核对三组等式：$k_3$ 值对反向、$k_3$ 梯度对前向、奖励损失梯度对反向。记得用不同的分布；分布相等时所有梯度都为零，错误实现也可能看似正确。

1. 当 $r=0.6$、$A>0$、边界为 $[0.8,1.2]$ 时，为什么 PPO 仍更新这个 token？CISPO 用多大权重？
2. 为什么每次扰动都重算采样权重的有限差分会与 detach 后的 $k_3$ 自动微分不一致？扰动时应固定哪些数值？

## 6. 延伸阅读与导航

[GAE](https://arxiv.org/abs/1506.02438) · [PPO](https://arxiv.org/abs/1707.06347) · [DeepSeekMath](https://arxiv.org/abs/2402.03300) · [DAPO](https://arxiv.org/abs/2503.14476) · [GSPO](https://arxiv.org/abs/2507.18071) · [GiGPO](https://arxiv.org/abs/2505.10978) · [Approximating KL Divergence](https://joschu.net/blog/kl-approx.html)

[ALGORITHMS.md](../../../ALGORITHMS.md)

[上一章: 29](../part4-rsi/ch29_rsi_grounding_limits.md) · [下一篇: 教程目录](../README.md)
