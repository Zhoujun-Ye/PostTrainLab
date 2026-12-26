**简体中文** · [English](../../en/part3-agentic-rl/ch25_agentic_replay_hybrid.md) · [返回教程目录](../README.md) · [返回仓库主页](../../../README.md)

# 第 25 章 · 稀有成功轨迹回放：在线信用与模仿学习

## 本章导读与核心问题

八次尝试全部失败。若奖励只有 0 和 1，每条轨迹的中心化奖励都是 $0-0=0$。单次成功率为 5% 时，八次独立尝试全败的概率高达 $0.95^8\approx0.663$。智能体需要见识一次成功的补救过程，在线基线却要反映它**实际采到了什么**。Experience Replay 能同时满足这两个要求吗？

Rare Success Replay 把早期检查点或更强策略找到的、通过验证的轨迹存下来。缓存中的一次成功说明解法存在，却不能说明当前策略每八次就能成功一次。

## 直觉与图解

假设旧轨迹先用错了工具路径，读到报错后修正路径，最终修好了缺陷。模仿学习可以保留这段完整的补救过程。与此同时，相对信用仍然只在新采样组里估计。

```mermaid
flowchart TD
  A["在线尝试：0, 0, 0, 0"] --> B["在线均值：0"]
  B --> C["裁剪 RL 损失"]
  D["回放补救轨迹：已验证"] --> E["屏蔽观测"]
  E --> F["加权动作 NLL"]
  C --> G["损失相加，更新策略"]
  F --> G
```

反过来，若把第四次失败换成一条保证成功的旧轨迹，均值就成了 0.25。标准化前，剩下每条失败轨迹都得 $-0.25$。三次失败之间没有新增任何信息能说明谁更接近成功。分数的变化完全来自选样方式。

## 核心数学与算法

### 策略偏移：动作是谁采的？

先考虑行为策略 $\pi_\beta$ 在任务 $x$ 上采到的**未经筛选**的轨迹 $\tau$。假设行为分布覆盖目标分布，初始条件与环境转移机制相同。每轮贡献一个动作概率和一个观测概率：

$$
P_\pi(\tau\mid x)=\prod_{k=1}^T\pi(a_k\mid h_k)P_{\mathcal{E}}(o_k\mid h_k,a_k).
$$

在同一条记录上取比值，观测因子相消。再把每个动作按自回归方式展开为 token $z_t$，只在策略动作处令 $m_t=1$：

$$
w(\tau)=\frac{P_\theta(\tau\mid x)}{P_{\pi_\beta}(\tau\mid x)}
=\prod_k\frac{\pi_\theta(a_k\mid h_k)}{\pi_\beta(a_k\mid h_k)}
=\prod_{t:m_t=1}\frac{\pi_\theta(z_t\mid z_{<t})}{\pi_\beta(z_t\mid z_{<t})}.
$$

工具输出虽然不进入乘积，仍是 $z_{<t}$ 的一部分。对轨迹统计量 $f$，加权后 $\mathbb{E}_ {P_{\pi_\beta}}[wf]$ 等于 $\mathbb{E}_ {P_\theta}[f]$。但哪怕每次比值只有 1.01，连乘 1,000 次也约为 20,959。对数域求和能改善数值稳定性，解决不了统计方差问题。

### 选择偏差：哪些轨迹被留下了？

记行为策略的成功概率为 $p_\beta(x)>0$。只保留成功轨迹后，采样分布变为

$$
q_+(\tau\mid x)=\frac{P_{\pi_\beta}(\tau\mid x)\mathbf{1}\lbrace R(\tau)=1\rbrace}{p_\beta(x)}.
$$

给这个分布乘上 $w$，筛选指示函数和归一化因子都还在。即使两个策略完全相同、$w=1$，也不可能抽出失败轨迹。仅凭普通策略比值无法从全胜缓存还原完整轨迹分布。

固定组大小为 $G$，放入一条必胜轨迹和 $G-1$ 条独立在线轨迹，后者成功率为 $p=p_{\theta_{\mathrm{old}}}(x)$。由期望的线性性，

$$
\bar{R}_ {\mathrm{mix}}=\frac{1+\sum_{i=1}^{G-1}R_i}{G},
\qquad \mathbb{E}[\bar{R}_{\mathrm{mix}}]=\frac{1+(G-1)p}{G}
=p+\frac{1-p}{G}.
$$

$$
\mathbb{E}[R_i-\bar{R}_{\mathrm{mix}}]=-\frac{1-p}{G}
\quad (i\text{ online}).
$$

取 $G=8,p=0.05$，基线期望跃升至 0.16875。任务越难，偏移越大，恰好也是最想借用回放的时候。这里算的是**中心化奖励**，若再除以随机标准差或裁剪梯度，不能直接沿用这个数值。

### Off-Policy Hybrid：合并损失，分开算基线

仅用新数据最小化 $\mathcal{L}_ {\mathrm{RL}}=-J_{\mathrm{RL}}$。对固定缓存 $\mathcal{B}_+$ 中每条满足 $N^+=\sum_t m_t>0$ 的已验证轨迹，先在轨迹内平均动作负对数似然（NLL），再在轨迹间平均：

$$
\mathcal{L}_ {\mathrm{hybrid}}=\mathcal{L}_ {\mathrm{RL}}
-\lambda_{\mathrm{NLL}}\mathbb{E}_ {\tau^+\sim\mathcal{B}_ +}
\left[\frac{1}{N^+}\sum_t m_t\log\pi_\theta(z_t\mid z_{<t})\right].
$$

求导时缓存固定，不用对抽样概率求导；但当前策略给回放动作算出的对数概率**必须**保留梯度：

$$
\nabla_\theta\mathcal{L}_ {\mathrm{hybrid}}=\nabla_\theta\mathcal{L}_ {\mathrm{RL}}
-\lambda_{\mathrm{NLL}}\mathbb{E}_ {\tau^+\sim\mathcal{B}_ +}
\left[\frac{1}{N^+}\sum_t m_t\nabla_\theta\log\pi_\theta(z_t\mid z_{<t})\right].
$$

当 $\lambda_{\mathrm{NLL}}>0$ 时，梯度下降会提高示范动作的似然，方向对应从示范分布到策略的正向 KL。这样有机会让在线策略重新采到足够多的成功样本，恢复组内比较。这是主动加入的辅助目标，不是对在线 RL 的无偏还原。

### 另一条路：真正按 token 混合采样

若**每个 token** 的实际行为分布确实为 $\mu_\alpha=(1-\alpha)\pi_{\theta_{\mathrm{old}}}+\alpha\pi_\beta$，其中 $0<\alpha<1$，就用它作分母。在同一前缀下，由第二项非负可得

$$
r_t^{\mathrm{mix}}(\theta)=\frac{\pi_\theta(z_t\mid z_{<t})}{\mu_\alpha(z_t\mid z_{<t})},
\qquad r_t^{\mathrm{mix}}(\theta_{\mathrm{old}})\le\frac{1}{1-\alpha}.
$$

$\alpha=0.2$ 时，旧参数处单个比值不超过 1.25。整条轨迹的乘积不受同一个 1.25 约束，策略任意漂移后也没有这项保证，更不能借此撤销结果筛选。若每局只选一次策略，得到的是乘积的混合，而非这里的混合后逐项相乘。

## 常见陷阱与工程洞察

> [!WARNING]
> 使用旧成功样本前，核对工具版本，并用当前验证器复验。观测机制变化会破坏概率相消；即使轨迹仍可复现，评分规则变化也可能使成功标签失效。

> [!TIP]
> 分开记录新采样成功率与回放 NLL。若模仿损失下降而在线成功率不变，应检查是否真正学会迁移，别把缓存里的成功也算进在线指标。

## 动手练习与自测

**回看练习 33。** [33_agentic_replay.py](../../../exercises/33_agentic_replay.py) · [测试](../../../tests/test_33_agentic_replay.py) · [参考实现](../../../reference/33_agentic_replay.py)

- 33a `rft_loss(log_probs, action_mask, verified)`：输入 `[B,T]` 对数概率和布尔动作掩码，以及 `[B]` 终局标签。成功补救轨迹中，工具出错前的动作也要保留。跳过未通过与无动作的行；若全部跳过，返回可求导的零。
- 33b `hybrid_replay_loss(online_loss, replay_log_probs, replay_mask, verified, weight)`：把 33a 的结果乘 `weight` 后加到给定在线损失上。保留两路梯度，不重算在线优势。

手算归约：两条通过验证的轨迹，动作 NLL 分别为 `[2]` 和 `[0,0,0]`，应得 $(2+0)/2=1$，而不是 $2/4$。若在线损失为 0.7、权重为 0.2，混合损失就是 0.9。

```bash
bash run-test 33
```

1. 即便缓存由当前策略采集，为什么只存成功仍会推高基线？
2. 没有可用回放时，在线损失及其梯度应有何变化？

## 延伸阅读与导航

在线部分可回看[多轮策略优化](ch22_agentic_mt_grpo.md)，再对比 [GiGPO 的任务内分组](ch23_agentic_tree_gigpo.md)需要哪些采样条件。

[算法索引](../../../ALGORITHMS.md) · [上一章 (24)](ch24_agentic_vapo_vineppo.md) · [下一章 (26)](ch26_agentic_context_scaling.md)
