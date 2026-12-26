**简体中文** · [English](../../en/part4-rsi/ch28_rsi_search_distill_evolution.md) · [返回教程目录](../README.md) · [返回仓库主页](../../../README.md)

# 第 28 章 · 搜索、蒸馏与自我演化

## 1. 本章导读与核心问题

慢速求解器可以尝试八次，部署后的学生只能答一次。**学生究竟该模仿哪个分布？搜索优势在蒸馏时会损失多少？** Expert Iteration 把构造更好的决策规则与用模型拟合这条规则分开。产物换成程序、课程或训练代码的修改时，这个区分依然重要。

## 2. 直觉与图解

```mermaid
flowchart TD
    A["自博弈：提出并验证前沿任务"] --> B["搜索：每题尝试 N 次"]
    B --> C["验证：保留通过的轨迹"]
    C --> D["蒸馏：拟合新策略"]
    D --> E["晋级：在独立验证集上比较单次作答"]
    E -->|下一代| A
    C --> F["记录未解题与退步题"]
```

设 A、B、C 三种答案的概率为 $(0.6,0.3,0.1)$，只有 B 和 C 通过。单次成功率是 0.4，独立尝试四次至少成功一次的概率是 $1-0.6^4=0.8704$。但在有成功的条件下，**第一个通过的答案**有 75% 是 B、25% 是 C，并非各半。

| 量 | 例中数值 | 分母 |
|---|---|---|
| 基础成功率 | 0.4 | 所有单次抽样 |
| 期望覆盖率 | 0.8704 | 所有四次尝试组 |
| 验证目标的奖励 | 1 | 仅限通过的样本 |
| 学生成功率 | 未知 | 拟合后的新单次抽样 |

## 3. 核心数学与算法

### 1. Search-Verify-Distill：构造教师

固定题目 $x$，把旧策略简记为 $\pi$。设 $R$ 为二元奖励，$p=\sum_y\pi(y)R(y)>0$。对一个通过的 $y$，按首次成功的位置求和：

$$
\mathbb{P}(\text{first pass is }y)=\pi(y)\sum_{j=0}^{N-1}(1-p)^j
=\pi(y)\frac{1-(1-p)^N}{p}.
$$

除以至少成功一次的概率。尝试上限从条件分布中消失了，却**仍然决定哪些题能进入训练**：

$$
T_{\mathrm{RS}}(y\mid x)=\frac{\pi(y\mid x)\mathbf{1}[R(x,y)=1]}{p(x)},\qquad
\mu_{\mathrm{solved}}(x)\propto\mu(x)[1-(1-p(x))^N].
$$

若没有支持（$p=0$），就没有目标。仅为分析，约定这些题保持原策略。其余题因 $R^2=R$，理想条件奖励为 $p/p=1$。所以理想搜索增益为 $\mathbb{E}_\mu[(1-p)\mathbf{1}[p>0]]$。当 $p$ 极小但为正时，理想空间很大，有限预算下却几乎拿不到样本。

面对连续评分，可以用 Gibbs 重加权进行软选择。这里 $\beta$ 是**逆温度**：

$$
T_\beta(y)=\frac{\pi(y)e^{\beta R(y)}}{Z(\beta)},\qquad
Z(\beta)=\sum_y\pi(y)e^{\beta R(y)}.
$$

取零时得到 $\pi$。二元奖励下通过的概率质量为 $pe^\beta/(1-p+pe^\beta)$，故 $p>0$ 时让 $\beta$ 趋于无穷就得到拒绝采样分布。对归一化因子求两次导数，就能看出奖励为何不降：

$$
\mathbb{E}_ {T_\beta}R=\frac{Z'}{Z},\qquad
\frac{d}{d\beta}\frac{Z'}{Z}=\frac{Z''}{Z}-\left(\frac{Z'}{Z}\right)^2
=\mathrm{Var}_ {T_\beta}(R)\ge 0.
$$

再把 $\log(T_\beta/\pi)=\beta R-\log Z$ 分别在两个分布下取期望并相减，得到更实用的恒等式。对 $\beta>0$：

$$
\mathbb{E}_ {T_\beta}R-\mathbb{E}_ {\pi} R
=\frac{D_{\mathrm{KL}}(T_\beta \parallel \pi)+D_{\mathrm{KL}}(\pi \parallel T_\beta)}{\beta}
\ge\frac{D_{\mathrm{KL}}(T_\beta \parallel \pi)}{\beta}.
$$

这里保证的是搜索所用的奖励。Best-of-N 和树搜索也会改变目标分布，却不一定服从这个 Gibbs 公式。

### 2. Distillation：算清投影损失

固定搜索教师 $T$，在策略族 $\Pi$ 中选择 $q\in\Pi$，最小化：

$$
\mathbb{E}_ {\mu} D_{\mathrm{KL}}(T \parallel q)
=\mathbb{E}_ {\mu}\sum_y T(y\mid x)\log T(y\mid x)
-\mathbb{E}_{\mu,T}\log q(y\mid x).
$$

第一项是教师负熵，不随 $q$ 变化。因此在验证样本上做最大似然（RFT）就是近似前向 KL 投影。OPD 则在学生生成的前缀上查询教师；在线 RLVR 还可以利用新采到的失败轨迹。STaR 可以在给定正确答案后为失败题补推理，练习 38 没有这一步。

拟合出的学生最多损失多少奖励？当 $0\le R\le1$ 时，由 $\sum_y(T-q)=0$ 可以减去常数 $1/2$，再用 Pinsker 不等式：

$$
\left|\sum_y(R-1/2)(T-q)\right|
\le\frac{1}{2}\sum_y|T-q|
=D_{\mathrm{TV}}(T,q)\le\sqrt{D_{\mathrm{KL}}(T \parallel q)/2}.
$$

在**同一个** $\mu$ 下取平均，对凹函数平方根用 Jensen 不等式。记 $\varepsilon=\mathbb{E}_ {\mu} D_{\mathrm{KL}}(T \parallel q)$、$J(q)=\mathbb{E}_{\mu,q}R$。加减教师分数：

$$
J(q)-J(\pi)=\underbrace{J(T)-J(\pi)}_ {\Delta_{\mathrm{search}}}
-[J(T)-J(q)]\ge\Delta_{\mathrm{search}}-\sqrt{\varepsilon/2}.
$$

在这些前提下，搜索提升 0.12、残余 KL 为 0.02 nat，至少能保证提升 0.02。下界为负只表示无法判定。训练交叉熵不等于残余 KL，换评分器或换任务分布也不能直接沿用保证。

### 3. 下一轮继承的是课程、档案库，还是研究能力？

自博弈中，对 $0<\hat{p}_k(x)<1$ 附近的新题验题、去重，再搜索和拟合，最后与固定题库组对比。小样本试跑零成功并不证明没有支持。验证集别丢掉旧题型。

在 AlphaEvolve 式档案库里，保存三元组 $(c,s(c),d(c))$：程序、实测适应度、区分生态位的描述符。从 $\mathcal{P}_t$ 选多样的父代 $B_t$，用 $\pi(\cdot\mid B_t)$ 提议修改，只接纳正确的候选 $\mathcal{V}_t$。若评分稳定且各生态位保留精英：

$$
\mathcal{P}_ {t+1}=\mathrm{Select}(\mathcal{P}_ {t}\cup\mathcal{V}_ {t}),\qquad
F_{t+1}^{\star}=\max\left(F_t^{\star},\max_{c\in\mathcal{V}_t}s(c)\right)\ge F_t^{\star}.
$$

没有有效候选就保留旧最优。即使权重冻结也有此保证。用成功的父代与修改配对来训练，是另一项干预。

| 主张 | 等预算对照 |
|---|---|
| 档案库更好 | 固定提案者，换初始与演化后的父代 |
| 提案者更强 | 两代模型从同一档案库起步，用相同隐藏输入评测 |
| 研究循环更有效 | 跨代比较每单位总成本带来的有效训练栈改进，并设冻结训练方案对照 |

## 4. 常见陷阱与工程洞察

> [!WARNING]
> 把所有通过样本混在一起平均，会偏向简单题。已解题等权只能消除题间通过次数的影响，不能消除一道题完全没被采中的偏差。

> [!TIP]
> 若某算子只占运行时间的 10%，速度翻倍也只能节省总时间的 5%。研究型修改要在完整规模复测，计入 rollout、I/O 和所有被淘汰的实验。

> [!NOTE]
> 完整系统可用独立验证集决定晋级。练习中的 `heldout` 只用于报告，不能充当晋级依据。

## 5. 动手练习与自测

主练习38 · [38_search_distill.py](../../../exercises/38_search_distill.py) · [测试](../../../tests/test_38_search_distill.py) · [参考实现](../../../reference/38_search_distill.py)

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 38
POSTTRAINLAB_TARGET=reference bash run-test 38
```

实现 `verified_loss` 时，令 $a_{ij}$ 为布尔通过掩码，$n_i=\sum_j a_{ij}$，$I=\lbrace i:n_i>0\rbrace$。用 `[B,k]` 的 ID 从 `[B,V]` 中取对数概率。保留重复样本：第一题通过三次，第二题通过一次，四个权重分别为 $1/6,1/6,1/6,1/2$。

$$
L=-\frac{1}{|I|}\sum_{i\in I}\frac{1}{n_i}\sum_j a_{ij}\log q_\theta(y_{ij}\mid x_i).
$$

只有 logits 接收梯度。若 $I$ 为空，返回可微的零。`search_distill_round` 的流程如下：

1. 拒绝划分重叠、任一集合为空或 `k < 1`。清掉旧梯度。逐行累加留出题正确答案的概率再平均，得到精确 Held-Out Pass@1。
2. 在 `no_grad` 下用 `torch.multinomial`、`replacement=True` 和传入的随机生成器对训练题采样。仅查询训练行的 `verifier`。
3. 有通过样本才对固定候选重算带梯度的训练 logits，更新一次。否则跳过更新，报告标量零损失。返回脱离计算图的 `candidates`、`accepted`、`loss`、`coverage`、`before`、`after`。

**自测**

1. 为什么提高尝试上限会改变入选题目的构成，却不改变 B 在首次通过答案中 75% 的占比？
2. 若档案库最优分上涨，但同父代起步时新旧提案者打平，哪项提升仍未得到证明？

## 6. 延伸阅读与导航

[Expert Iteration](https://arxiv.org/abs/1705.08439) · [RFT](https://arxiv.org/abs/2308.01825) · [STaR](https://arxiv.org/abs/2203.14465) · [AlphaEvolve](https://deepmind.google/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/)

[ALGORITHMS.md](../../../ALGORITHMS.md)

[上一章: 27](ch27_rsi_rl_foundations.md) · [下一篇: 29](ch29_rsi_grounding_limits.md)
