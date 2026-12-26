**简体中文** · [English](../../en/part2-post-training/ch10_dapo_drgrpo.md) · [返回教程目录](../README.md) · [返回仓库主页](../../../README.md)

# 第 10 章 · DAPO 与 Dr. GRPO：谁在给 token 分配权重？

## 1. 本章导读与核心问题

长推理的 RLVR 训练中，错误回答越来越长。是模型偏爱啰嗦，还是损失函数让长错答的每一步都少受了一点惩罚？DAPO 同时改变裁剪、采样、归约和奖励。Dr. GRPO 则追问：**如果去掉依赖这批样本的两个除数，会发生什么？**

## 2. 直觉与图解

先冻结同一组回答：2 个 token 的正确回答和 8 个 token 的错误回答，奖励为 1 和 0，长度上限 10。关闭长度惩罚，忽略稳定项。中心化后是 $\pm0.5$，标准化后是 $\pm1$。在新旧策略相同且无 KL 时：

| 方法 | 正确每步 | 错误每步 | 两条回答各自的系数和 |
|---|---:|---:|---|
| GRPO | +0.25 | -0.0625 | +0.5, -0.5 |
| DAPO | +0.10 | -0.10 | +0.2, -0.8 |
| Dr. GRPO | +0.025 | -0.025 | +0.05, -0.2 |

GRPO 给每份回答相同的归约权重，后两者给每个有效 token 相同的分母。最后一列只是系数相加；不同位置的 score 梯度方向不同，不能把它当作梯度范数。

## 3. 核心数学与算法

### DAPO 的四个改动

**1. Clip-Higher。** 在相同前缀下，旧概率 $p_0$ 增加 $\Delta p$，则 $r=\pi_\theta/\pi_{\theta_{\mathrm{old}}}=1+\Delta p/p_0$。从 0.01 到 0.0125 与从 0.50 到 0.5025，绝对增量相同，比值却是 1.25 和 1.005。

$$
F_{a,b}(r,A)=\min(rA,\mathrm{clip}(r,1-a,1+b)A).
$$

令 $a=0.2,b=0.28$，正优势的稀有 token 在 1.25 仍有梯度，而对称 0.2 已压平。负优势的下界仍是 0.8。扩大的是探索动作继续获得强化的空间，不是硬性概率约束。

**2. Dynamic Sampling。** 用正确性 $c_i\in\lbrace0,1\rbrace$ 判断是否保留组，事件为 $E=\lbrace0<\sum_i c_i<G\rbrace$。给定题目独立采样，单次通过概率为 $p_x$。扣除全对、全错，用 Bayes 公式得

$$
q_G(x)=1-p_x^G-(1-p_x)^G,\qquad
p_{\mathrm{eff}}(x)=\frac{p_{\mathcal{D}}(x)q_G(x)}{\mathbb{E}_ {x'\sim p_{\mathcal{D}}}[q_G(x')]}.
$$

每次换新题，平均要采 $1/\mathbb{E}[q_G]$ 组才能留一组。两类题原本等概率，$G=2$，通过率分别为 0.5 和 0.9，接受率为 0.5 和 0.18。保留组中前者占 $0.5/0.68\approx74$%。这个分布会随策略变化。

**3. Token 级归约。** 对保留组中的回答集合 $I$，设 $L_i$ 为有效长度，$A_i$ 为逐题标准化后的优势。不加参考 KL，最大化

$$
J_{\mathrm{DAPO}}=\mathbb{E}\left[
\frac{\sum_{i\in I}\sum_{t=1}^{L_i} F_{a,b}(r_{i,t},A_i)}
{\sum_{i\in I}L_i}\right].
$$

整个保留批次只除一次。若两个微批有 10 和 90 个有效 token，合并均值要按 1:9 加权，不能各占一半。

**4. 超长奖励塑形。** 硬截断容易把“还没写完”和“推理错误”混在一起。设上限 $T$、窗口 $0<W\le T$，用连续斜坡提前给出长度代价：

$$
P(L)=\mathrm{clip}\left(\frac{T-W-L}{W},-1,0\right),\qquad R_i=\mathrm{score}_i+P(L_i).
$$

$T=100,W=20$ 时，长度 80、90、100、110 的惩罚分别是 0、-0.5、-1、-1。用 $R_i$ 算优势，不对离散长度求导。窗口越宽，越短的答案也可能受罚。

```text
for batch in initial_then_reserve:
    sample_once_and_freeze(batch)
    keep = nonconstant_per_group(acc)
    A = standardize_per_group(score + optional_length_penalty)
    fill_slots_in_order(keep, A)
    if full: break
if any_survivors:
    repeat epochs: minimize(-retained_token_mean(F_low_high(r, A)))
```

### Dr. GRPO：固定分母改变了什么？

保留组均值基线，不除标准差，恢复对称裁剪。单组目标为

$$
D_i=R_i-\bar{R},\qquad
J_{\mathrm{Dr.GRPO}}=\mathbb{E}\left[
\frac{1}{GT}\sum_i\sum_{t=1}^{L_i} F_{\epsilon,\epsilon}(r_{i,t},D_i)\right].
$$

在活动分支起点，$\nabla_\theta r=\nabla_\theta\log\pi_\theta$。把三种目标都写成 score 的加权和，令 $A_i=D_i/(\hat{\sigma}+\delta)$，单组系数依次为

$$
w_{i,t}^{\mathrm{GRPO}}=\frac{A_i}{G L_i},\qquad
w_{i,t}^{\mathrm{DAPO}}=\frac{A_i}{\sum_j L_j},\qquad
w_{i,t}^{\mathrm{Dr.GRPO}}=\frac{D_i}{GT}.
$$

把所有回答长度翻倍但仍在上限内，DAPO 的每步系数减半，Dr. GRPO 不变。再看二元奖励，$\sum_i D_i^2/G=\hat{p}(1-\hat{p})$，中等难度组的中心化信号均方最大。标准化会把非退化组的均方拉到接近一。这与是否做长度归约是两个独立选择。

## 4. 常见陷阱与工程洞察

> [!WARNING]
> 不要用塑形后的分数筛组。全对但长度不同仍拒绝；通过筛选后分数恰好打平也仍计入分母。惩罚太强会牺牲需要长推理的题，按长度分桶检查准确率。

> [!NOTE]
> 筛选改变保留题目的分布，但若原先被拒组更新严格为零且各组等权，全局重采样的期望更新只是原来的常数倍。改用 token 权重或加入塑形后要重新分析。

## 5. 动手练习与自测

20 比较固定轨迹，先做筛选、DAPO、Dr. GRPO 和长度惩罚，GSPO 与 CISPO 留待后文。21 字典用 `acc` 筛选、`score` 计分；单张量看原始分数变化。`length_window=0` 关闭惩罚。备用批次耗尽后，空位保留原行、优势归零；全拒则跳过更新。22 分母是 `B*G*T`，不是掩码之和。

- [20_rlvr_variants.py](../../../exercises/20_rlvr_variants.py) · [测试](../../../tests/test_20_rlvr_variants.py) · [参考实现](../../../reference/20_rlvr_variants.py)
  `informative_groups`, `dapo_loss`, `dr_grpo_loss`, `gspo_loss`, `cispo_loss`, `overlong_penalty`
- [21_dapo_step.py](../../../exercises/21_dapo_step.py) · [测试](../../../tests/test_21_dapo_step.py) · [参考实现](../../../reference/21_dapo_step.py)
  `dapo_step`
- [22_dr_grpo_step.py](../../../exercises/22_dr_grpo_step.py) · [测试](../../../tests/test_22_dr_grpo_step.py) · [参考实现](../../../reference/22_dr_grpo_step.py)
  `dr_grpo_step`

在仓库根目录测试自己的实现：

```bash
export POSTTRAINLAB_TARGET=exercises
bash run-test 20
bash run-test 21
bash run-test 22
```

1. 若全组都正确但一条接近上限，为什么不能先扣长度分再筛选？
2. 只提高配置上限而不改已有回答，哪一种归约的系数会变？假设长度惩罚关闭。

## 6. 延伸阅读与导航

[DAPO](https://arxiv.org/abs/2503.14476) · [Dr. GRPO](https://arxiv.org/abs/2503.20783) · [Qwen2.5-32B recipe](https://github.com/verl-project/verl-recipe/blob/main/dapo/run_dapo_qwen2.5_32b.sh) · [算法索引](../../../ALGORITHMS.md)

[上一章 · ch09](ch09_grpo.md) · [下一章 · ch11](ch11_gspo.md)
