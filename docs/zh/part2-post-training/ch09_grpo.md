**简体中文** · [English](../../en/part2-post-training/ch09_grpo.md) · [返回教程目录](../README.md) · [返回仓库主页](../../../README.md)

# 第 09 章 · GRPO：同一道题，多试几次

## 1. 本章导读与核心问题

一道难题得 0.6 分可能很出色，简单题得 0.6 分却可能很糟。PPO 训练 critic 估计前缀价值。Group Relative Policy Optimization（GRPO）换了个比较对象：**同一策略在同一道题上的其他尝试表现如何？** 省去价值模型的显存和训练开销，代价是多次生成，并且只知道整条回答赢没赢。

## 2. 直觉与图解

同一题采样四次，只有第一份通过。比较三种处理方式，暂时忽略数值稳定项：

```text
reward               1        0        0        0
minus group mean    .75     -.25     -.25     -.25
GRPO               1.732   -0.577   -0.577   -0.577
RLOO               1.000   -0.333   -0.333   -0.333
```

第一条对照其余三条时，基线为零。第二条对照其余三条时，基线是三分之一。GRPO 则让所有人共用同一个均值和标准差。三行优势符号相同，并不意味着跨题权重相同。

## 3. 核心数学与算法

### 组内标准化到底放大了什么？

给定 $x$，从 $b=\pi_{\theta_{\mathrm{old}}}$ 独立采样 $G$ 条，验证得到 $R_i$。用总体标准差，优势广播到有效 token：

$$
\bar{R}=\frac{1}{G}\sum_i R_i,\quad
\hat{\sigma}^2=\frac{1}{G}\sum_i(R_i-\bar{R})^2,\quad
\hat{A}_{i,t}=\hat{A}_i=\frac{R_i-\bar{R}}{\hat{\sigma}+\delta}.
$$

二元奖励有 $R_i^2=R_i$，所以 $\hat{\sigma}^2=\hat{p}-\hat{p}^2$，其中 $\hat{p}=\bar{R}$。混合组中忽略很小的 $\delta$ 可得

$$
\hat{A}_ {\mathrm{pass}}=\sqrt{\frac{1-\hat{p}}{\hat{p}}},\qquad
\hat{A}_{\mathrm{fail}}=-\sqrt{\frac{\hat{p}}{1-\hat{p}}}.
$$

唯一一次成功得到 $\sqrt{G-1}$。这是对**已出现的**稀有成功加权。全对或全错时分子全为零，加稳定项也造不出对比，只有额外的 KL 项等仍可能起作用。

### 从回答优势到 token 梯度

在各自前缀上记 $r_{i,t}=\pi_\theta/b$，$u_{i,t}=\pi_{\mathrm{ref}}/\pi_\theta$。用第 07 章的单侧裁剪，最大化

$$
F(r,A)=\min(rA,\mathrm{clip}(r,1-\epsilon,1+\epsilon)A),\quad
k_3(u)=u-1-\log u.
$$

$$
J=\mathbb{E}\left[\frac{1}{G}\sum_i\frac{1}{L_i}\sum_{t=1}^{L_i}
\left(F(r_{i,t},\hat{A}_ {i})-\beta k_3(u_{i,t})\right)\right].
$$

在采样起点，不计 KL，利用 $\nabla_\theta r=r\nabla_\theta\log\pi_\theta$，每个 token 的 score 系数为 $\hat{A}_i/(G L_i)$。同优势下，20 个 token 的正确答案比 100 个 token 的正确答案每步强化强五倍。反过来，长错答每步受罚更轻。这是 Length Bias，不是模型已经学会判断哪一步错了。

```text
old = snapshot(actor)
responses, mask, log_old = sample_groups(old, prompts, G)
A = freeze(standardize_per_prompt(verify(responses, mask)))
repeat epochs:
    log_new = replay(actor, prompts, responses)
    gain = F(exp(log_new - log_old), A[..., None])
    if beta > 0: gain -= beta * k3(exp(log_ref - log_new))
    minimize(-mean(masked_mean_per_response(gain, mask)))
```

### RLOO 与 REINFORCE++：基线和尺度分开看

RLOO 不让自己参与基线。对 $G>1$，从总分扣除自己可得

$$
b_{-i}=\frac{G\bar{R}-R_i}{G-1},\qquad
R_i-b_{-i}=\frac{G}{G-1}(R_i-\bar{R}).
$$

同题独立、on-policy 且用序列 log-prob **之和**时，$g_i=\nabla_\theta\log\pi_\theta(y_i\mid x)$ 与基线独立，$\mathbb{E}[b_{-i}g_i\mid x]=\mathbb{E}[b_{-i}\mid x]\nabla_\theta 1=0$。所以 RLOO 无偏，含自己的均值仅让期望梯度乘上 $(G-1)/G$。若再除以随机长度或组内标准差，就不能照搬这个证明。

- REINFORCE++-Baseline 先逐题中心化，再对全批回答统一标准化，保留跨题尺度关系。练习 15 的损失另加 $\beta(\log\pi_\theta-\log\pi_{\mathrm{ref}})^2/2$。
- 普通 REINFORCE++ 在 token 奖励中扣 k1，末位加分，逆序累加无折扣回报，再跨所有有效 token 白化。不按组中心化，$G=1$ 也可用。

### 采样预算和覆盖率为什么会错位？

单次成功率为 $p$，扣除全对和全错即可得到混合概率。预算为 $B$ 次生成时，期望混合组数还要乘上能采的题数：

$$
q_G(p)=1-p^G-(1-p)^G,\qquad
\mathbb{E}[N_{\mathrm{mixed}}]=\lfloor B/G\rfloor\mathbb{E}_x[q_G(p_x)].
$$

例如 $B=32,p=0.5$，$G=2$ 得 8 组，$G=4$ 只得 7 组。每题更容易获得对比，不等于总对比更多。再看 $f_k(p)=1-(1-p)^k$，它单调且在 $k>1$ 时为凹函数：

$$
\mathbb{E}_x[f_k(p_x)]\le f_k(\mathbb{E}_x[p_x]),\qquad
\Delta\mathrm{Pass@}k\approx\mathbb{E}_x[k(1-p_x)^{k-1}\Delta p_x].
$$

两题从 $(0.4,0.4)$ 变到 $(0.9,0)$，平均 Pass@1 从 0.4 升到 0.45，Pass@2 却从 0.64 降到 0.495。固定独立解码下，反转意味着有题退步，不证明题内多样性减少。恰在 $p$ 近零、覆盖率边际收益接近 $k$ 时，混合概率也接近零。

## 4. 常见陷阱与工程洞察

> [!WARNING]
> 先审计罕见成功。灵敏度 $s$、假阳性率 $\alpha$、真实通过率 $p$ 下，记录成功中误判占 $\alpha(1-p)/(sp+\alpha(1-p))$。固定正假阳性率时，越难的题，唯一的“成功”越可能是误判。

> [!TIP]
> 末步算错也会让前面正确的推导一起受罚。排查时分开记录混合率、答案长度和验证器错误，别只盯平均奖励。

## 5. 动手练习与自测

15 对照各损失的归约轴。16 冻结旧概率，k3 的当前分支仍求导；17 只更新一次，不裁剪；18 复用回报，不重复加 KL。19 比较拒绝后换题与原题重试：前者按混合概率重排题目，后者保留原题分布但可能永远等不到成功。

- [15_grpo.py](../../../exercises/15_grpo.py) · [测试](../../../tests/test_15_grpo.py) · [参考实现](../../../reference/15_grpo.py)
  `group_advantages`, `grpo_loss`, `rloo_advantages`, `rloo_loss`, `reinforce_plus_plus_advantages`, `reinforce_plus_plus_loss`, `reinforce_plus_plus_baseline_advantages`, `reinforce_plus_plus_baseline_loss`
- [16_grpo_step.py](../../../exercises/16_grpo_step.py) · [测试](../../../tests/test_16_grpo_step.py) · [参考实现](../../../reference/16_grpo_step.py)
  `grpo_step`
- [17_rloo_step.py](../../../exercises/17_rloo_step.py) · [测试](../../../tests/test_17_rloo_step.py) · [参考实现](../../../reference/17_rloo_step.py)
  `rloo_step`
- [18_reinforce_pp_step.py](../../../exercises/18_reinforce_pp_step.py) · [测试](../../../tests/test_18_reinforce_pp_step.py) · [参考实现](../../../reference/18_reinforce_pp_step.py)
  `reinforce_pp_step`
- [19_group_sampling.py](../../../exercises/19_group_sampling.py) · [测试](../../../tests/test_19_group_sampling.py) · [参考实现](../../../reference/19_group_sampling.py)
  `sampling_stats`, `filter_gradients`

在仓库根目录测试自己的实现：

```bash
export POSTTRAINLAB_TARGET=exercises
bash run-test 15
bash run-test 16
bash run-test 17
bash run-test 18
bash run-test 19
```

1. $G=2$ 时，RLOO 与仅减均值的优势差多少倍？
2. 给唯一成功更大权重，为什么无法解决全错组的问题？

## 6. 延伸阅读与导航

[DeepSeekMath](https://arxiv.org/html/2402.03300#S4.SS1) · [ScaleRL](https://arxiv.org/html/2510.13786#S5) · [Yue et al.](https://arxiv.org/abs/2504.13837) · [Verifier errors](https://arxiv.org/html/2605.25252v1) · [OpenRLHF](https://openrlhf.readthedocs.io/en/latest/agent_training.html) · [算法索引](../../../ALGORITHMS.md)

[上一章 · ch08](ch08_dpo.md) · [下一章 · ch10](ch10_dapo_drgrpo.md)
