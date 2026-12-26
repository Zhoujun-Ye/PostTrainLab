**简体中文** · [English](../../en/part2-post-training/ch12_cispo.md) · [返回教程目录](../README.md) · [返回仓库主页](../../../README.md)

# 第 12 章：CISPO：截断权重，保留梯度

## 1. 本章导读与核心问题

假设一段正确推理里，某个关键 token 的概率已经翻倍。下一轮重放时，还要继续鼓励它吗？PPO-Clip 认为这一步已经走得够远。MiniMax-M1 提出的 Clipped Importance Sampling Policy Optimization（CISPO）则保留鼓励，只限制这个 token 的重要性权重。

## 2. 直觉与图解

旧概率为 0.1，新概率为 0.2，优势为 3，上界为 1.2。把横轴想成新 log-prob，比较两个最大化目标的斜率：

```text
ratio = 2
PPO   : min(2 * 3, 1.2 * 3)     -> flat branch -> slope 0
CISPO : detach(1.2) * 3 * log p -> live log p  -> slope 3.6
```

把优势改成 −3，PPO 选的是更负的 −6，斜率也是 −6；CISPO 的斜率则是 −3.6。可见 CISPO 既能让消失的信号回来，也能压低过大的反向纠偏。

## 3. 核心数学与算法

### 从乘积法则看 Stop-Gradient

令 $h_{it}=(x_i,y_{i,<t})$，$\ell_{it}=\log\pi_\theta(y_{it}\mid h_{it})$。旧策略和优势固定。省略下标，取 $a=1-\epsilon_{\mathrm{low}}$、$b=1+\epsilon_{\mathrm{high}}$：

$$
r=e^{\ell-\ell_{\mathrm{old}}},\qquad w=\min(b,\max(a,r)),\qquad
J_{\mathrm{PPO}}=\min(rA,wA).
$$

PPO 在未饱和分支利用 $\nabla_\theta r=r\nabla_\theta\ell$。CISPO 改用下面的目标。$m$ 标记有效动作，$\operatorname{sg}$ 前向原样返回，反向导数为零。

$$
J_{\mathrm{CISPO}}=\mathbb E\left[
\frac{\sum_{i,t}m_{it}\operatorname{sg}(w_{it})A_i\ell_{it}}
{\sum_{i,t}m_{it}}\right].
$$

$$
\nabla_\theta J_{it}
=A_i\ell_{it}\underbrace{\nabla_\theta\operatorname{sg}(w_{it})}_{0}
+w_{it}A_i\nabla_\theta\ell_{it}.
$$

同一组边界下，下表给出乘在 $A\nabla_\theta\ell$ 前的系数（边界取区间内约定）。

| $A$ | $r$ | PPO-Clip | CISPO |
|---|---|---|---|
| $>0$ | $r<a$ | $r$ | $a$ |
| $>0$ | $a\le r\le b$ | $r$ | $r$ |
| $>0$ | $r>b$ | 0 | $b$ |
| $<0$ | $r<a$ | 0 | $a$ |
| $<0$ | $a\le r\le b$ | $r$ | $r$ |
| $<0$ | $r>b$ | $r$ | $b$ |

若 $a>0$，非零优势不会因裁剪而失去梯度通路。MiniMax-M1 和练习只设上界，即 $a=0$，很小的比率不会被抬高。

### 一次采样，多次更新

```text
ids, mask, old = rollout_without_grad()
scores = verify(ids, mask)
A = (scores - group_mean) / (population_std + 1e-6)
repeat epochs:
    new = replay_log_probs(ids)
    weight = detach(min(exp(new - old), max_ratio))
    loss = -mean_valid(weight * broadcast(A) * new)
    zero_grad(); backward(loss); step()
```

## 4. 常见陷阱与工程洞察

> [!WARNING]
> 不做 detach 时，区间内对 $rA\ell$ 求导会多出 $rA\ell\nabla_\theta\ell$，甚至可能翻转方向。若把整个乘积 detach，连要保留的通路也断了。

> [!NOTE]
> 新旧策略一致且区间包含 1 时，第一步两者的策略梯度相同，损失数值却未必相同。之后的更新仍可把概率推得更远。上界既不约束实际比率，也不限制整个梯度范数。

> [!TIP]
> 比较变体时先问“哪两个策略”，再问“裁什么”。DAPO 放宽 PPO 上界，GSPO 裁长度归一化的序列比率，CISPO 冻结新旧策略的权重。第 17 章的 TIS 则校正同一快照下训练与推理引擎的偏差。

## 5. 动手练习与自测

- 主练习 [24_cispo_step.py](../../../exercises/24_cispo_step.py) · [测试](../../../tests/test_24_cispo_step.py) · [参考实现](../../../reference/24_cispo_step.py)
- 回顾 [20_rlvr_variants.py](../../../exercises/20_rlvr_variants.py) · [测试](../../../tests/test_20_rlvr_variants.py) · [参考实现](../../../reference/20_rlvr_variants.py)

- `cispo_step`：独立实现。按提示顺序每行重复 G 次，每步所有行都用指定 generator 调用 `torch.multinomial`。保留 EOS 0，屏蔽后续抽样。只验证一次，非有限分数须在更新前报错。
- G 至少为 2，生成长度和轮数为正，温度有限且为正。采样和重放都用相同温度，概率、分数、损失用 FP32。每轮一次完整前缀前向，位置 `P-1+t` 预测第 t 个回答 token（从 0 计）。返回脱图字典：`ids`, `mask`, `old_log_probs`, `advantages` 为 `[B,G,T]`，除 ids 外无效位清零；`losses` 记录各轮更新前的值。
- 练习 20 的 `cispo_loss` 接收 `[N,T]` 的逐 token 输入，仅 `new` 求导。对照 `informative_groups`, `dapo_loss`, `dr_grpo_loss`, `gspo_loss`, `overlong_penalty`，分别找出筛选、归一化和长度惩罚发生在哪里。

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 24
POSTTRAINLAB_TARGET=exercises bash run-test 20
```

**自测**

1. 为什么只测第一轮斜率可能漏掉裁剪错误？
2. 当 $A<0,r=0.1$ 时，正下界和仅设上界的版本有何差别？

## 6. 延伸阅读与导航

[MiniMax-M1](https://arxiv.org/html/2506.13585) · [MiniMax-M2.5](https://huggingface.co/MiniMaxAI/MiniMax-M2.5) · [算法索引](../../../ALGORITHMS.md)

[上一章: 11](ch11_gspo.md) · [下一章: 13](ch13_opd.md)
