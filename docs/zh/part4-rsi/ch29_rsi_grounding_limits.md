**简体中文** · [English](../../en/part4-rsi/ch29_rsi_grounding_limits.md) · [返回教程目录](../README.md) · [返回仓库主页](../../../README.md)

# 第 29 章 · Model Collapse、古德哈特定律与独立评测

## 1. 本章导读与核心问题

训练验证器的通过率比上周翻了一倍。求解器是学会了任务、摸清了评分偏好，还是不再尝试少见解法？**Grounding 的关键是用训练循环无法自行改写的证据检验结果。** 要查两本账：分布里丢了什么，通过集合里又混进了什么？

## 2. 直觉与图解

假设检查器能拦下 99% 的错解，认出 90% 的正解。到了真实正确率仅 1% 的前沿任务，你会把所有通过的答案都拿来训练吗？

```mermaid
flowchart TD
    A["10000 个候选答案"] --> B["100 个正解"]
    A --> C["9900 个错解"]
    B --> D["90 个真阳性"]
    B --> E["漏掉 10 个正解"]
    C --> F["99 个假阳性"]
    C --> G["拦下 9801 个错解"]
    D --> H["189 个通过，仅 90 个正确"]
    F --> H
```

通过样本中只有 $90/189\approx47.6$% 正确。从相同分布多抽十倍，两类数量一起放大，精确率不会因此改善。漏掉的十个正解也很重要：如果它们恰好用了冷门但有效的策略，下一代可能再也见不到它。

## 3. 核心数学与算法

### 1. Model Collapse：分布越收越窄，中心却在游走

从 $\mathcal{N}(\mu_0,\sigma_0^2)$ 出发。每代从上一代拟合的分布独立抽取 $n\ge2$ 个观测，丢弃旧数据，再用最大似然拟合高斯分布。记均值和方差为 $m_k,v_k$，初值 $m_0=\mu_0,v_0=\sigma_0^2$。注意分母是 $n$，不是 $n-1$。

$$
m_k=\frac{1}{n}\sum_i Y_i,\qquad
v_k=\frac{1}{n}\sum_i(Y_i-m_k)^2
=\frac{1}{n}\sum_i(Y_i-m_{k-1})^2-(m_k-m_{k-1})^2.
$$

最后一步绕旧中心展开，平均偏差正好等于均值位移。给定历史 $\mathcal{F}_ {k-1}$，第一项期望为 $v_{k-1}$；由独立性，位移平方的期望为 $v_{k-1}/n$。令 $r=(n-1)/n$，反复使用全期望公式：

$$
\mathbb{E}[v_k\mid\mathcal{F}_ {k-1}]=r v_{k-1},\qquad
\mathbb{E} v_k=r^k\sigma_0^2.
$$

再令 $\xi_j=m_j-m_{j-1}$。条件均值为零，所以 $\mathbb{E} m_k=\mu_0$。这**不代表**单次运行会被拉回原点。对 $i<j$，早先的位移已知，故 $\mathbb{E}[\xi_i\xi_j]=\mathbb{E}[\xi_i\thinspace\mathbb{E}(\xi_j\mid\mathcal{F}_{j-1})]=0$。于是方差可以相加：

$$
\mathrm{Var}(m_k-\mu_0)=\sum_{j=1}^k\frac{\mathbb{E} v_{j-1}}{n}
=\frac{\sigma_0^2}{n}\sum_{j=0}^{k-1}r^j
=\sigma_0^2(1-r^k).
$$

取 $n=10,k=10$，单个拟合分布内部平均只剩约 35% 的初始方差，另约 65% 体现为**不同运行之间的中心差异**。把多次运行混起来看，反而可能看不出每一次都变窄了。

### 2. 离散长尾与 Distribution Shift

概率质量为 $a$ 的策略，在独立样本中缺席的概率为 $(1-a)^n\approx e^{-na}$（$a$ 很小时）。取 $a=0.001,n=100$，缺席概率约 90.5%。若直接用未平滑频数重估，缺席就是零概率；没有外部数据，零就是吸收态。

这个模型的支持集不会扩大。熵却未必**每次**都降：90:10 的分布也能抽出 50:50 的样本。由于 $\mathbb{E}[p_{k+1}\mid p_k]=p_k$，由熵的凹性可知条件期望不增。神经网络共享参数，并不一定有严格的零概率吸收态。不要把高斯衰减率直接套给大模型，应直接检查行为。

两道等权题的成功率从 $(0.8,0.1)$ 变为 $(1,0)$。平均 Pass@1 从 45% 升到 50%。但逐题计算 $1-(1-p_x)^{10}$ 再平均，Pass@10 却从约 82.6% 跌到 50%。有一整道题已经解不出来了。

### 3. Proxy Reward 与验证瓶颈

记代理奖励为 $\hat{R}=R^{\star}+\delta$。最大化 $\mathbb{E}_ {\pi}\hat{R}-\beta D_{\mathrm{KL}}(\pi \parallel \pi_{\mathrm{ref}})$ 得到下式。这里 $\beta>0$ 是惩罚系数，等于第 28 章逆温度的**倒数**。

$$
\pi_\beta(y\mid x)\propto\pi_{\mathrm{ref}}(y\mid x)e^{\hat{R}(x,y)/\beta},\qquad
\mathbb{E}_ {\pi_\beta}R^{\star}=\mathbb{E}_ {\pi_\beta}\hat{R}-\mathbb{E}_ {\pi_\beta}\delta.
$$

在参考分布上均值为零的误差，经过筛选后均值可能为正。$\beta$ 越小，高代理分越占优势。若代理分增加 0.08，平均误差却增加 0.12，**真实效用反而损失 0.04**。同源自评模型可能与生成器共享盲点。

二元验证下，记 $p^{\star}=\mathbb{P}(R^{\star}=1)$，误报率 $f=\mathbb{P}(\hat{R}=1\mid R^{\star}=0)$，漏报率 $h=\mathbb{P}(\hat{R}=0\mid R^{\star}=1)$。先按真实结果划分，再以通过为条件：

$$
\mathbb{P}(\hat{R}=1)=p^{\star}(1-h)+(1-p^{\star})f,\qquad
\mathbb{P}(R^{\star}=1\mid\hat{R}=1)=\frac{p^{\star}(1-h)}{p^{\star}(1-h)+(1-p^{\star})f}.
$$

要让真阳性过半，在 $0<p^{\star}<1$ 时必须有 $f<p^{\star}(1-h)/(1-p^{\star})$。开头例子的门槛约为 0.91%。即使确定性检查器一行没改，策略找到新的错误类型后，$f$ 也可能升高。要在当代输出上重新估计。

## 4. 常见陷阱与工程洞察

| 领域 | 主检查 | 仍可能误通过 | 独立审计 |
|---|---|---|---|
| 形式数学 | 证明内核 | 证明正确，命题翻译错了 | 对照原题和形式命题 |
| 代码与算子 | 测试和性能分析 | 未测形状、隐蔽数值误差 | 隐藏边界样例与精度检查 |
| 机器学习研究 | 验证实验 | 针对榜单调参或碰巧选中好种子 | 预先锁定任务，多种子复测 |
| 开放任务 | 人评或量表 | 风格偏好、遗漏质量维度 | 对最终产物做独立盲评 |

> [!WARNING]
> 反复用于晋级的验证集已参与选择。另留完全未触碰的最终审计集，不能用不断上升的自评分代替。

> [!TIP]
> 评分器换版时，保存两代策略的输出，分别交给**新旧两个**评分器。在同一评分器下比较策略，在相同输出上比较评分器。记录提案者、档案库、检查器、环境版本与预算。

> [!NOTE]
> 抽查新验证的解法，记录由对转错的题号，比较多个预算下的 Pass@k。措辞变化可以提高 token 熵，即使每个答案用的都是同一个策略。

## 5. 动手练习与自测

回顾练习38 · [38_search_distill.py](../../../exercises/38_search_distill.py) · [测试](../../../tests/test_38_search_distill.py) · [参考实现](../../../reference/38_search_distill.py)

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 38
POSTTRAINLAB_TARGET=reference bash run-test 38
```

用一个思想实验跟踪 `search_distill_round`：训练行和留出行共享一对 logits。训练 `verifier` 只接受 A，留出行的 `truth` 却只有 B 正确。只要采到 A，`verified_loss` 就会推高 A。在直接共享这两个 logits、用正学习率普通 SGD 更新时，B 的概率会下降。于是 `coverage` 可以为 1，同时 `after < before`。这能发现分歧，却不能单凭它断定是验证器失准还是任务分布变化。

1. 开头例子若误报率减半，按总体比例计算，通过答案中有多少是真的？
2. 两个策略、两个评分器交叉复评时，哪两种比较能区分检查器变严与策略变差？

## 6. 延伸阅读与导航

[Model Collapse](https://arxiv.org/abs/2305.17493) · [Scaling Laws for Reward Model Overoptimization](https://arxiv.org/abs/2210.10760) · [HumanEval and Pass@k](https://arxiv.org/abs/2107.03374)

[ALGORITHMS.md](../../../ALGORITHMS.md)

[上一章: 28](ch28_rsi_search_distill_evolution.md) · [下一篇: 附录 A](../appendix/appendix_a_theoretical_synthesis.md)
