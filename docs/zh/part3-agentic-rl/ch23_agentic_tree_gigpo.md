**简体中文** · [English](../../en/part3-agentic-rl/ch23_agentic_tree_gigpo.md) · [返回教程目录](../README.md) · [返回仓库主页](../../../README.md)

# 第 23 章 · 步骤级信用分配：Tree-GRPO 与 GiGPO

## 本章导读与核心问题

智能体找到了缺陷，改对了代码，却又把修改覆盖了。最终测试失败，Episode Credit 给这三步分到的相对评价完全一样。要判断第二步改得好不好，**能否固定此前的排查过程，只换一个动作试试？** 另一条连文件都没找到的轨迹，很难回答这个问题。

Step-Level Credit Assignment 的难点是找到可比的决策。Tree-GRPO 在采样时主动构造共享历史；GiGPO（Group-in-Group Policy Optimization）在采样后从独立轨迹里找出可比的访问。两者都不用训练 critic。读公式时要分清两件事：**样本从哪里来，分数又给了谁？**

## 直觉与图解

复现错误后，保存工作区快照。从这里尝试三个动作，每个动作再续跑两次。叶子记录的是最终验证结果，并非验证器直接给第一个动作打的分。

```mermaid
flowchart LR
  X["任务 x"] --> U["同一失败测试：父节点价值 0.5"]
  U --> A["修解析器：1, 1"]
  U --> B["检查输入：1, 0"]
  U --> C["原样重试：0, 0"]
  A --> D["1 - 0.5 = +0.5"]
  B --> E["0.5 - 0.5 = 0"]
  C --> F["0 - 0.5 = -0.5"]
```

中间的动作一胜一负，**局部边**的分数为零，两条**完整轨迹**却可以一正一负。至于复现错误这一步是否必要，这次分叉没有提供任何对照，因为所有分支都已经做过了。

## 核心数学与算法

### Tree-GRPO：每片叶子做两次比较（36c）

记 $\mathcal{T}_j$ 为第 $j$ 棵树的完整轨迹组，$\mathcal{P}$ 为同一提示下所有完整轨迹组成的大组。即使奖励相同，每片采出的叶子也单独计数。用 $\mu_S,\sigma_S$ 表示组 $S$ 的奖励均值与总体标准差，论文公式 6–7 给完整轨迹 $H$ 的分数为

$$
Z_S(H)=\frac{R(H)-\mu_S}{\sigma_S+\delta},
\qquad \hat{A}(H)=Z_{\mathcal{T}_ {j}}(H)+Z_{\mathcal{P}}(H),\quad \delta>0.
$$

若两棵树分别为 `[1,1]` 和 `[0,0,0,0]`，树内项都为零。把叶子合起来，均值为 $1/3$，而非两棵树均值的平均数 $1/2$。忽略极小的稳定项，赢家仍得 $\sqrt{2}$，输家得 $-1/\sqrt{2}$。树形采样改变了样本结构，这条公式的计分单位仍是轨迹。

### 单处分叉：为什么信号会缩小（36a）

设子节点 $v_b$ 下有 $M_b$ 片有效叶子。先求各子树均值，再按叶子数加权，就能还原父节点下所有叶子的均值：

$$
Y_b=\hat{V}(v_b)=\frac{1}{M_b}\sum_{\tau\in\mathcal{L}(v_b)}R(\tau),
\quad \hat{V}(u)=\frac{\sum_b M_bY_b}{\sum_b M_b},
\quad C_b=Y_b-\hat{V}(u).
$$

只有各子树等大时，才能一般性地把基线写成 $B\ge2$ 个孩子的算术平均。把待评价的分支单独拆出来：

$$
C_b=\frac{B-1}{B}Y_b-\frac{1}{B}\sum_{j\ne b}Y_j
=\frac{B-1}{B}\left(Y_b-\frac{\sum_{j\ne b}Y_j}{B-1}\right)
=\frac{B-1}{B}C_b^{\mathrm{LOO}}.
$$

为什么要留一法（leave-one-out）？固定 $h=h_u$，在同一环境下，用 $\pi=\pi_{\theta_{\mathrm{old}}}$ 独立采样各兄弟动作及后续子树。令 $g_b$ 为旧参数处的 $\nabla_\theta\log\pi_\theta(a^{(b)}\mid h)$。动作概率之和为 1，求导得 $\nabla_\theta 1=0$，所以这个对数梯度的期望为零。对 $j\ne b$ 有

$$
\mathbb{E}[Y_jg_b\mid h]=\mathbb{E}[Y_j\mid h]\mathbb{E}[g_b\mid h]=0,
\qquad \mathbb{E}[Y_b\mid h,a^{(b)}]=Q^\pi(h,a^{(b)}).
$$

对剩下的自身项，先给定采到的动作求期望。利用同一个零均值恒等式，还可以减去 $V^\pi(h)$ 而不改变结果：

$$
\mathbb{E}[C_bg_b\mid h]
=\frac{B-1}{B}\mathbb{E}[(Q^\pi(h,a^{(b)})-V^\pi(h))g_b\mid h].
$$

因此 LOO 恢复了精确的条件策略梯度。这一证明针对**未标准化的局部差值**，不能直接套到 36c 的两个随机标准化项上。共享前缀的好处也能算出来：把 $R$ 拆成 $(R-V^\pi(h))+V^\pi(h)$，前一项的条件均值为零，交叉项消失：

$$
\mathrm{Var}(R\mid x)=
\mathbb{E}[\mathrm{Var}(R\mid h)\mid x]
+\mathrm{Var}(V^\pi(h)\mid x).
$$

兄弟作差抵消了共同起点的价值，排除了第二项对应的差异。第一项里仍有后续动作与工具随机性的影响。

### GiGPO：复用访问记录，不用快照（36b）

先在同一任务的轨迹之间算出 Episode Credit $\hat{A}_ {i}^{\mathrm{ep}}$。再倒推每轮剩余回报，按 Anchor State $s=\phi(h_{i,k})$ 归并**访问记录**，不要求轮次相同：

$$
G_{i,k}=\sum_{m=k}^{T_i}\gamma^{m-k}r_{i,m},
\qquad \mathcal{G}(s)=\lbrace(j,l):\phi(h_{j,l})=s\rbrace.
$$

$$
\hat{A}_ {i,k}^{\mathrm{step}}=\frac{G_{i,k}-\bar{G}_ {\mathcal{G}(s)}}{\sigma_{\mathcal{G}(s)}+\delta},
\qquad \hat{A}_ {i,k}=\hat{A}_ {i}^{\mathrm{ep}}+\omega\hat{A}_{i,k}^{\mathrm{step}}.
$$

单例组或常数组的局部项为零。若两次访问回报为 0 和 1，局部项约为 $-1,+1$。即使失败轨迹的整局优势为 $-0.6$，其中表现较好的那一轮在 $\omega=0.8$ 时仍可得到 $-0.6+0.8=0.2$。做裁剪更新时只广播给该轮动作 token。令 $\omega=0$ 就回到只看整局的 GRPO。

**相同画面等于相同决策点吗？** 当代表性访问足够多时，由迭代期望可得极限基线 $b_s=\mathbb{E}[G\mid s]=\mathbb{E}[V^\pi(H)\mid\phi(H)=s]$。在标准化之前，加减当前历史的价值：

$$
\mathbb{E}[G-b_s\mid h,a]=Q^\pi(h,a)-b_s
=A^\pi(h,a)+\underbrace{V^\pi(h)-b_s}_{\text{anchor mismatch}}.
$$

末项处处为零的条件是锚点保留了回报的条件均值。假设两个历史画面相同、出现频率相等，却分别剩五轮和一轮，价值为 0.8 和 0.2。共用基线 0.5 后，第一个历史里表现平平的动作也会凭空多得 0.3。多采样只会把这个不恰当的基线估得更准。

## 常见陷阱与工程洞察

> [!WARNING]
> 快照要包含未显示的编辑、工具状态和剩余预算。只对最后一次观测做哈希容易误合并；把每个时间戳也算进去又可能只剩单例。

> [!TIP]
> 抽查锚点碰撞时，同时统计有同组回报差异的有效轮次占比。重访率高并不代表有可用的比较信号。

## 动手练习与自测

[36_agentic_credit.py](../../../exercises/36_agentic_credit.py) · [测试](../../../tests/test_36_agentic_credit.py) · [参考实现](../../../reference/36_agentic_credit.py)

- 36a `tree_branch_advantages`：从 `[K,S]` 到 `[K]`。用 `[1]` 对比 `[0,0,0]`，应得 `[0.75,-0.25]`。为零的是按叶子数加权的和，不是普通和。
- 36b `gigpo_advantages`：`returns` 已折扣。在每个任务内对 `[B,G,T]` 的有效位置分组，再广播 `[B,G]` 的整局优势，别让填充位置也分到分数。
- 36c `tree_grpo_advantages`：保持 `[B,M,S]`，忽略空树。36b、36c 都用总体标准差加 `std_eps`，填充位置输出零。三个函数的结果都要脱离计算图。

```bash
bash run-test 36
```

1. 两个等大分支时，为什么包含自身的基线让梯度只剩 LOO 的一半？
2. 哪个项还能奖励一棵全胜的树？为什么局部分叉做不到？

## 延伸阅读与导航

3](https://arxiv.org/html/2509.21240#S3) · [GiGPO 

[算法索引](../../../ALGORITHMS.md) · [上一章 (22)](ch22_agentic_mt_grpo.md) · [下一章 (24)](ch24_agentic_vapo_vineppo.md)
