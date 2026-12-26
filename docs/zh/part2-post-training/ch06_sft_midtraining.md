**简体中文** · [English](../../en/part2-post-training/ch06_sft_midtraining.md) · [返回教程目录](../README.md) · [返回仓库主页](../../../README.md)

# 第 06 章 · Mid-Training、SFT 与后训练评估

## 1. 本章导读与核心问题

假设两份代码都通过了单元测试，一份有清晰的边界检查，另一份靠冗长的特判过关。**只给一个通过位，模型怎么知道你更喜欢哪份？** 先弄清反馈能区分什么，再决定怎样优化。

示范会告诉模型人通常怎样写；偏好对可以在两份正确答案中选优。InstructGPT 用奖励模型把比较推广到新回答，DPO 直接拟合已有比较。教师还能给出逐步的概率分布，但要看它指导的前缀是不是学生真会遇到的。

## 2. 直觉与图解

```text
Pre-Training       Mid-Training       SFT / Cold-Start      RLVR
raw text      ->   long context  ->   tool calls       ->   verified outcomes
                   math + code        error recovery
```

Mid-Training 仍然预测下一个 token，但会调整位置编码、拉长文档，并提高数学、代码和合成推理轨迹的占比。SFT 再演示怎样发起工具调用、读懂报错、改正参数。顺序并非铁律，例如也可以在 RL 后用 on-policy distillation 整合专项能力。

把成功率从 0.1% 提到 5%，独立采样 32 次至少成功一次的概率就从约 3.2% 升到 80.6%。这就是冷启动对 RL 的第一重意义：让值得强化的轨迹出现。第二重意义和采样次数无关。

## 3. 核心数学与算法

### 验证器决定通过率，参考策略保留哪些习惯？

固定问题 $x$，令 $C$ 为通过集合，$p=\pi(C\mid x)$，$q=\pi_{\mathrm{ref}}(C\mid x)$，两者均在零和一之间。二元奖励的期望就是 $p$。将回答概率拆成“类别概率 × 类内条件概率”，取对数再求和：

$$
D_{\mathrm{KL}}(\pi \parallel \pi_{\mathrm{ref}})
=D_{\mathrm{KL}}(\mathrm{Bern}(p) \parallel \mathrm{Bern}(q))
+pD_C+(1-p)D_{C^c},
\qquad D_S=D_{\mathrm{KL}}(\pi(\cdot\mid S) \parallel \pi_{\mathrm{ref}}(\cdot\mid S)).
$$

固定 $p$，最大化 $p-\beta D_{\mathrm{KL}}$ 时，正的 $\beta$ 要求两个类内散度都为零。对剩余的 Bernoulli 项求导，令目标导数为零：

$$
1-\beta\log\frac{p^{\star}(1-q)}{q(1-p^{\star})}=0
\quad\Longrightarrow\quad
\frac{p^{\star}}{1-p^{\star}}=e^{1/\beta}\frac{q}{1-q}.
$$

若参考策略在正确解中按 3:1 分配两种写法，精确的无限制序列最优解仍是 3:1。SFT 作为固定参考时，就这样为验证器没说清的行为提供了依据。参数共享和有限采样下没有这项保证。

### 从似然到前缀分布

拼接 $z=(x,y)$，仅在回答目标上令 $m_t=1$。设 $L=\sum_t m_t$，则单条回答的负对数似然与教材的等回答权重损失分别是

$$
N_\theta=-\sum_t m_t\log\pi_\theta(z_t\mid z_{<t}),\qquad
\mathcal{L}_ {\mathrm{SFT}}=\mathbb{E}_ {(x,y)\sim\mathcal{D}_ {\mathrm{SFT}}}[N_\theta/L].
$$

先去掉长度除数。记示范分布为 $P$，模型为 $Q$。展开 KL Divergence，示范熵不含参数；再将序列概率的乘积取对数，未来 token 的条件概率求和为一，于是固定 $x$ 有

$$
\mathbb{E}_ {P}[N_\theta]-\mathcal{H}(P)
=D_{\mathrm{KL}}(P \parallel Q)
=\sum_t\mathbb{E}_ {h_t\sim d_t^P}
[D_{\mathrm{KL}}(P(\cdot\mid h_t) \parallel Q(\cdot\mid h_t))].
$$

这既证明序列 MLE 与 forward KL 梯度相同，也解释了 teacher forcing 的盲点：$h_t=(x,y_{<t})$ 来自示范。若模型自己填错工具名，下一步看到的前缀可能从未受过监督。这种 exposure bias 正是让学生自己采样、再给反馈的理由。

### 两种平均，一次更新

两条回答分别有 1 和 3 个目标，平均损失为 2 和 4。等回答平均是 3，练习的全局 token 平均是 $(2+12)/4=3.5$。把批次拆小不应改变后者。

```text
count = sum(mask[:, 1:])
if count == 0: return zero
optimizer.zero_grad()
for ids, mask in microbatches:
    predictions = actor(ids)[:, :-1].float()
    backward(sum_cross_entropy(predictions, ids[:, 1:], mask[:, 1:]) / count)
optimizer.step()
```

### 会做、能找到、能选中

单次通过率是 Pass@1。独立试 $k$ 次，用补事件算 Pass@k；已有 $n$ 次独立试验、其中 $c$ 次通过时，枚举所有大小为 $k$ 的子集等价于下面的无偏估计，不必真枚举：

$$
\mathrm{Pass@}k=1-(1-p)^k,\qquad
\widehat{\mathrm{Pass@}k}=1-\frac{\binom{n-c}{k}}{\binom{n}{k}}.
$$

若 $n=5,c=2,k=3$，只有全错的那一组失败，估计值为 0.9。若前五个解析答案是 `B B A A C`，标准答案 A，Maj@3 却选 B。Maj@k 按众数选答案，不需要验证器帮忙挑。

## 4. 常见陷阱与工程洞察

> [!WARNING]
> 损失掩码不隔离注意力。prompt 应可见但不计分；打包独立样本还需块对角因果注意力，避免后一题偷看前一题。

> [!TIP]
> 固定解码条件，逐题估计后再平均。平均 Pass@1 上升、Pass@k 下降提示覆盖退化，但不能单凭这点断言同一题的解法变少。第 09 章会解释原因。

## 5. 动手练习与自测

06 在移位后忽略 `-100`，全空时保留零梯度路径；07 全空时连带权重衰减的更新也跳过。08 要求 $1\le k\le n$，用连乘代替阶乘，返回 float64 的覆盖估计；投票只取前 $k$ 个，并列取最小 ID。

- [06_masked_sft.py](../../../exercises/06_masked_sft.py) · [测试](../../../tests/test_06_masked_sft.py) · [参考实现](../../../reference/06_masked_sft.py)
  `masked_sft_loss`
- [07_sft_step.py](../../../exercises/07_sft_step.py) · [测试](../../../tests/test_07_sft_step.py) · [参考实现](../../../reference/07_sft_step.py)
  `sft_step`
- [08_post_training_metrics.py](../../../exercises/08_post_training_metrics.py) · [测试](../../../tests/test_08_post_training_metrics.py) · [参考实现](../../../reference/08_post_training_metrics.py)
  `pass_at_k`, `majority_at_k`

在仓库根目录测试自己的实现：

```bash
export POSTTRAINLAB_TARGET=exercises
bash run-test 6
bash run-test 7
bash run-test 8
```

1. 如果 SFT 只用于第一次采样，不作为参考，3:1 的结论还成立吗？
2. 为什么对每个微批的平均损失直接求和会改变长回答的权重？

## 6. 延伸阅读与导航

[InstructGPT](https://arxiv.org/abs/2203.02155) · [DPO](https://arxiv.org/abs/2305.18290) · [DeepSeek-V4.1-Flash](https://arxiv.org/html/2609.19969v1#S5.SS1) · [算法索引](../../../ALGORITHMS.md)

[上一章 · ch05](../part1-foundations/ch05_nstep_gae.md) · [下一章 · ch07](ch07_ppo.md)
