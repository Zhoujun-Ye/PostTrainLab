**简体中文** · [English](../../en/part2-post-training/ch08_dpo.md) · [返回教程目录](../README.md) · [返回仓库主页](../../../README.md)

# 第 08 章 · DPO：从一对回答学偏好

## 1. 本章导读与核心问题

同一道题，标注者选了 A 而不是 B。常规 RLHF 可以先学一个打分器，再让策略生成新回答去争取高分。Direct Preference Optimization（DPO）直接问：**相对于参考策略，当前策略把胜者的胜算提高了多少？** 更新时既不需要单独训练奖励模型，也不必在线采样。

## 2. 直觉与图解

假设参考策略给胜者和败者的概率是 0.20 和 0.10。更新后两者都下降，分别为 0.15 和 0.025。其余概率分给了未比较的回答。设 $\beta=1$：

```text
                 winner / loser     relative odds     predicted preference
reference        .20 / .10 = 2       2 / 2 = 1         1 / (1+1) = .50
policy           .15 / .025 = 6      6 / 2 = 3         3 / (1+3) = .75
```

损失从 $-\log 0.5$ 降到 $-\log 0.75$。胜者更难采到了，偏好预测却更准了。这里的 0.75 是比较模型的预测，不是生成胜者的概率。

## 3. 核心数学与算法

### 第一步：把奖励写回策略

固定 $x$，简记 $q=\pi_{\mathrm{ref}}(\cdot\mid x)$。在 $q$ 的支持集内优化，设 $\beta>0$，奖励有限且配分函数有限。定义

$$
Z(x)=\sum_y q(y)e^{r(x,y)/\beta},\qquad
\pi^{\star}(y\mid x)=\frac{q(y)e^{r(x,y)/\beta}}{Z(x)}.
$$

这自然归一化。为什么它是唯一最优解？把奖励移进对数，再用 $Z(x)\pi^{\star}$ 替换分母：

$$
\mathbb{E}_ {\pi}[r]-\beta D_{\mathrm{KL}}(\pi \parallel q)
=-\beta\mathbb{E}_ {\pi}\log\frac{\pi(y)}{q(y)e^{r(x,y)/\beta}}
=\beta\log Z(x)-\beta D_{\mathrm{KL}}(\pi \parallel \pi^{\star}).
$$

在 $\pi>0$ 处应用 $-\log u\ge 1-u$，取 $u=\pi^{\star}/\pi$，可知散度至少为 $1-\sum_{y:\pi(y)>0}\pi^{\star}(y)\ge0$。等号要求两分布一致。于是对每个问题都得到唯一的 Gibbs 策略；反解却有一个只依赖问题的偏移：

$$
r(x,y)=\beta\log\frac{\pi^{\star}(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}+\beta\log Z(x).
$$

### 第二步：为什么不用遍历所有回答？

Bradley-Terry 模型设 $P(y_w\succ y_l\mid x)=\sigma(r_w-r_l)$，其中 $\sigma(z)=1/(1+e^{-z})$。两份回答的 $x$ 相同，偏移相减正好消失。用 $\pi_\theta$ 参数化候选最优策略，定义

$$
u_\theta(y)=\sum_{t=1}^{|y|}\log\frac{\pi_\theta(y_t\mid x,y_{<t})}{\pi_{\mathrm{ref}}(y_t\mid x,y_{<t})},
\qquad \Delta_\theta=\beta(u_\theta(y_w)-u_\theta(y_l)).
$$

$$
\mathcal{L}_ {\mathrm{DPO}}=-\mathbb{E}_ {(x,y_w,y_l)\sim\mathcal{D}_ {\mathrm{pref}}}
[\log\sigma(\Delta_\theta)].
$$

这里求和而不是平均，因为自回归序列概率是连乘。换成平均会让长度不同的两条回答按不同尺度参与比较。

### 第三步：哪些样本最有影响？

由 $\sigma'=\sigma(1-\sigma)$ 得 $(-\log\sigma(z))'=-\sigma(-z)$。离线数据和参考不求导，记 $g_y=\nabla_\theta\log\pi_\theta(y\mid x)$，于是

$$
\nabla_\theta\mathcal{L}_ {\mathrm{DPO}}
=-\beta\mathbb{E}[\sigma(-\Delta_\theta)(g_{y_w}-g_{y_l})].
$$

相对参考排得更差时，权重大于一半；优势很大时权重趋零。示例中的权重从 0.5 变成 0.25。只对胜者做 SFT 既没有败者梯度，也不知道这对样本是否已经很容易。

```text
ids, mask = flatten_pairs(batch)                 # [2B,L]
score(model) = sum_masked(log_softmax(model(ids)[:, :-1].float())
                          .gather_targets(ids[:, 1:]), mask[:, 1:])
relative = reshape(score(actor) - stop_gradient(score(reference)), [B,2])
margin = beta * (relative[:, 0] - relative[:, 1])
loss = mean(softplus(-margin))
zero_grad(); backward(loss); step()
```

### 从比较图看缺失的信息

若只比较过 A 与 B、C 与 D，把第一组的所有概率乘二，再给全部答案重新归一化，两条边上的对数差都不变。一般地，在每个连通分量上给 $u_\theta$ 加独立常数，归一化只消去一个自由度。无限制策略有 $K$ 个分量就剩 $K-1$ 个未确定的相对质量。再标一百次 A 与 B，也替代不了一次 B 与 C 的比较。

## 4. 常见陷阱与工程洞察

> [!WARNING]
> 同时看胜者和败者的绝对 log-prob。共享参数并不保证它们反向移动，也不能把跨分量的泛化当成标注证据。

> [!NOTE]
> 静态数据看不到新策略的新失误。迭代 DPO 可以更新偏好对，但不等于带价值基线的 on-policy 梯度。若标注者总偏爱长回答，改长度归一化或去掉参考也修不好标签。

## 5. 动手练习与自测

13 输入是四个 `[B]` 序列分数，用稳定的 `logsigmoid`，只让策略两路求导。14 从 `[B,2,L]` 开始，胜者在前；移位后按目标掩码计分，不采样。清掉旧梯度，更新一次，返回更新前已分离的标量损失。

- [13_dpo.py](../../../exercises/13_dpo.py) · [测试](../../../tests/test_13_dpo.py) · [参考实现](../../../reference/13_dpo.py)
  `dpo_loss`
- [14_dpo_step.py](../../../exercises/14_dpo_step.py) · [测试](../../../tests/test_14_dpo_step.py) · [参考实现](../../../reference/14_dpo_step.py)
  `dpo_step`

在仓库根目录测试自己的实现：

```bash
export POSTTRAINLAB_TARGET=exercises
bash run-test 13
bash run-test 14
```

1. 策略与参考完全相同时，为何损失是 $\log 2$ 而梯度不一定为零？
2. 把不同问题的回答配成一对，推导的哪一步会失效？

## 6. 延伸阅读与导航

[DPO](https://arxiv.org/abs/2305.18290) · [InstructGPT](https://arxiv.org/abs/2203.02155) · [算法索引](../../../ALGORITHMS.md)

[上一章 · ch07](ch07_ppo.md) · [下一章 · ch09](ch09_grpo.md)
