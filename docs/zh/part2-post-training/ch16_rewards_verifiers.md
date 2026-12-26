**简体中文** · [English](../../en/part2-post-training/ch16_rewards_verifiers.md) · [返回教程目录](../README.md) · [返回仓库主页](../../../README.md)

# 第 16 章 · 奖励设计、Reward Hacking 与自验证

## 1. 本章导读与核心问题

一个代码模型通过了更多训练测试，却在新输入上错得更多。优化器可能完全没出错：它学会了让 Verifier 点头。要定位问题，先区分**训练时能测量的代理奖励**和**真正关心的任务质量**。

## 2. 直觉与图解

审计 100 个答案：真正正确的 40 个中漏掉 4 个，错误的 60 个中放过 12 个。

```text
                 accepted   rejected
correct             36          4
incorrect           12         48
proxy = 48/100     truth = 40/100     bias = +0.08
```

假阳性率是 12/60，不是 12/48；后者回答的是“已通过的答案中有多少是错的”。假阴性率为 4/40。若真实正确率为 $a$，则平均偏差为 $(1-a)\mathrm{FPR}-a\thinspace\mathrm{FNR}$。两类错误可能恰好抵消，所以平均偏差为零也不能证明判分可靠。

## 3. 核心数学与算法

### Goodhart's Law：优化如何放大误差

写成 $\hat{R}=R_{\mathrm{true}}+\Delta R$，在同一提示和策略分布下，期望得分之差就是 $\mathbb{E}[\Delta R]$。关键在于策略会变，昨日审计的误差均值未必适用于今日样本。

固定提示，令 $\beta>0$，在参考策略支持集内优化。将奖励移进对数：

$$
J=\mathbb{E}_ {\pi}[\hat{R}]-\beta D_{\mathrm{KL}}(\pi \parallel \pi_{\mathrm{ref}})
=-\beta\sum_y\pi(y)\log\frac{\pi(y)}{\pi_{\mathrm{ref}}(y)e^{\hat{R}(y)/\beta}}.
$$

把分母归一化。设配分函数有限：

$$
Z=\sum_y\pi_{\mathrm{ref}}(y)e^{\hat{R}(y)/\beta},\qquad
\pi^{\star}_ {\hat{R}}(y)=\pi_{\mathrm{ref}}(y)e^{\hat{R}(y)/\beta}/Z.
$$

$$
J=\beta\log Z-\beta D_{\mathrm{KL}}(\pi \parallel \pi^{\star}_{\hat{R}}).
$$

KL 非负且仅在分布相同时为零，所以在所有允许的分布里最优解唯一。代入误差分解：

$$
\pi^{\star}_ {\hat{R}}(y)\propto\pi^{\star}_ {R_{\mathrm{true}}}(y)\exp(\Delta R(y)/\beta).
$$

若两个答案真实质量和参考概率相同，一个被多打 0.4 分，$\beta=0.2$ 时它的相对概率变为 $e^2\approx7.39$ 倍。减小正则会放大相对高估。即使参考分布上相关性很好，代理分数也可能继续上升而真实表现停滞甚至下降。

### 从偏好对到 Bradley-Terry

没有确定性规则时，可给 SFT 骨干加标量线性头 $r_\psi$。同题胜者与败者的分差为 $d=r_\psi(x,y_w)-r_\psi(x,y_l)$。设胜率为 $\sigma(d)$，观察到胜者后，负对数似然为

$$
\mathcal{L}=-\mathbb{E}\log\sigma(d)=\mathbb{E}\log(1+e^{-d}).
$$

单对导数为 $\sigma(d)-1$，排错的样本纠偏更强。把两个分数同时加上任意 $c(x)$，差值不变；最优策略分子和 Z 也同时乘以 $e^{c(x)/\beta}$。因此偏好数据无法确定跨提示的绝对零点，单个总分也不能指出哪句事实错了。

### 选择验证方式

- 代码和形式数学优先用 RLVR 单元测试或符号等价检查；对话风格可用标量 RM。开放写作可让生成式评审先给逐项批评再评分。
- 将量表拆为二值项 $c_j$，记 $R=\sum_{j=1}^K w_jc_j$。记录每项贡献，再用确定性产物检查和整体评审交叉验证，防止逐项达标却没解决问题。

```text
generate several candidates
verify each against independent evidence
retain verified solutions as training targets
evaluate first-attempt success on held-out tasks
```

这条自验证路径依赖 Generator–Verifier Gap：验证候选解确实比构造解容易。开放任务中定义可靠标准本身可能就和解题一样难。

## 4. 常见陷阱与工程洞察

> [!WARNING]
> Reward Hacking 常有三种表现：冗长、迎合或文风骗过 RM；硬编码样例骗过狭窄测试集；几乎零解题率时只学会格式标签。分别用等长事实对照、留出测试、独立报告格式与正确率来排查。

> [!NOTE]
> 多数投票可以平滑随机波动，却无法消除同一评审共享的偏见。更长的批评也不是独立证据。定期从当前策略的高分区重新抽检。

## 5. 动手练习与自测

- 主练习 [27_reward_model.py](../../../exercises/27_reward_model.py) · [测试](../../../tests/test_27_reward_model.py) · [参考实现](../../../reference/27_reward_model.py)
- 主练习 [28_reward_model_step.py](../../../exercises/28_reward_model_step.py) · [测试](../../../tests/test_28_reward_model_step.py) · [参考实现](../../../reference/28_reward_model_step.py)

- `pairwise_reward_loss` 接收两个 `[B]` 分数，使用稳定的 `-logsigmoid(d - margin)` 均值。可选固定 margin 默认为零，不求导；只给分数梯度，不加中心化项。
- `verifier_audit` 输入非空布尔向量 `truth, accepted`，依次返回 FPR、FNR、平均代理减真实值。某类分母为空时相应比率为 NaN。
- `reward_model_step` 独立实现。将先胜后负的 `[B,2,L]` 展平，模型输出 `[2B,L,1]`。按回答掩码找最后一个有效位置本身，不像预测下一 token 那样左移。用 FP32 算分数和无 margin 损失，清梯度、反传、更新，返回脱图的更新前 `[B,2]` 分数与标量损失。

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 27
POSTTRAINLAB_TARGET=exercises bash run-test 28
```

**自测**

1. 为什么整道题都多给一分与仅给某个答案多一分后果不同？
2. 若真实正确率下降而通过率上升，应优先抽查哪些答案？

## 6. 延伸阅读与导航

[Prompt-Level Reward Specifications](https://arxiv.org/html/2605.29275v1) · [算法索引](../../../ALGORITHMS.md)

[上一章: 15](ch15_data_curriculum.md) · [下一章: 17](ch17_rl_systems_infra.md)
