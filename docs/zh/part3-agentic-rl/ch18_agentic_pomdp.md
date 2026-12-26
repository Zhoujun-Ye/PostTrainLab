**简体中文** · [English](../../en/part3-agentic-rl/ch18_agentic_pomdp.md) · [返回教程目录](../README.md) · [返回仓库主页](../../../README.md)

# 第 18 章 · 智能体 POMDP 与观测掩码

## 1. 本章导读与核心问题

测试返回 `expected 4, got 3`，智能体改了边界条件，测试通过。**成功以后，模型应该更倾向于输出这行报错，还是更善于根据报错改代码？** 要回答这个问题，先别看哪些词重要，先看每个 token 是谁采样的。

单轮 RLVR 把整段回答当成一个动作，就得到 contextual bandit。即使写了 32K 个 token，中途也没有新证据。Agentic RL 中，一条很短的查询就能改变下一步决策。此时一道训练题除了指令，还要配初始状态、工具和验证器。

## 2. 直觉与图解

```mermaid
flowchart LR
 X["指令 x (0)"] --> A["运行测试 (1)"] --> O["失败日志 (0)"] --> B["修改并提交 (1)"] --> V["验证器: 0 或 1"]
 classDef act fill:#ccfbef,stroke:#087568,color:#123
 classDef obs fill:#fff1ca,stroke:#bf8100,color:#123
 class A,B act
 class O obs
```

括号里是 **Action Mask**，不是奖励。把每个框展开成 token，逐个重复对应的位。采样出的 EOS 属于智能体，框架插入的分隔符不属于。哪怕文本相同，掩码也可以相反。

假设解析器和计数器出错的先验概率各半。若计数器有错，诊断有九成概率指向它；若解析器有错，只有一成概率误指计数器。看到指向计数器的报告后，计数器出错的后验概率是 $0.9/(0.9+0.1)=0.9$。磁盘没变，但若选对模块就能修好，一次修复的把握已从五成升到九成。

## 3. 核心数学与算法

### 历史与 Belief State

记第 $k$ 轮前的环境隐状态为 $s_k$。仓库里还有智能体没读过的文件，可见历史不足以还原状态，这就是部分可观测马尔可夫决策过程（POMDP）。

$$
\tau=(x,a_1,o_1,\ldots,a_T,o_T),\quad
h_1=(x),\quad h_{k+1}=(h_k,a_k,o_k).
$$

用 $K(o,s'\mid s,a)$ 联合描述回复与下一状态。初始信念为 $b_1(s)=P_{\mathcal{E}}(s\mid x)$。给定 $h_k$ 后，策略只凭这段历史采样，故动作本身不再透露 $s_k$ 的额外信息。于是依次得到联合预测、观测似然和后验：

$$
F_k(o,s')=\sum_s b_k(s)K(o,s'\mid s,a_k),\qquad
P_{\mathcal{E}}(o\mid h_k,a_k)=\sum_{s'}F_k(o,s').
$$

$$
b_{k+1}(s')=\frac{F_k(o_k,s')}{\sum_u F_k(o_k,u)}.
$$

这就是贝叶斯更新：只保留与实际回复相符的切片，再归一化。它描述可利用的信息，不要求程序真的枚举所有仓库。

### 轨迹分解（Trajectory Factorization）

$$
P_\theta(\tau,s_{1:T+1}\mid x)=b_1(s_1)
\prod_{k=1}^T\pi_\theta(a_k\mid h_k)K(o_k,s_{k+1}\mid s_k,a_k).
$$

对隐状态路径求和。与这份记录相容的路径共享相同的策略因子，可以先提到求和号外。剩下的求和用刚才的信念递推逐轮计算：

$$
P_\theta(\tau\mid x)=\prod_{k=1}^T
\pi_\theta(a_k\mid h_k)P_{\mathcal{E}}(o_k\mid h_k,a_k).
$$

从 $b_1$ 归纳可知，**固定**历史和动作后，第二项没有策略参数。换策略仍会改变哪些历史更常出现。对固定奖励和 $J=\mathbb{E}[R(\tau)]$，利用 $\nabla P=P\nabla\log P$，再将每轮动作自回归展开：

$$
\nabla_\theta J=\mathbb{E}[R(\tau)\nabla_\theta\log P_\theta(\tau\mid x)],\qquad
\nabla_\theta\log P_\theta(\tau\mid x)=
\sum_{k=1}^T\sum_{j=1}^{|a_k|}\nabla_\theta\log\pi_\theta(a_{k,j}\mid h_k,a_{k,<j}).
$$

展平为 $z_{1:L}$。动作位置的条件平均得分为 $\sum_v\nabla_\theta\pi_\theta(v\mid z_{<t})=\nabla_\theta 1=0$。乘上只依赖前缀的基线 $c$ 仍为零，故有精确等式

$$
\nabla_\theta J=\mathbb{E}\left[\sum_{t=1}^L m_t
(R(\tau)-c(z_{<t}))\nabla_\theta\log\pi_\theta(z_t\mid z_{<t})\right].
$$

实践中常用组内或轮级优势估计替换括号里的差值。若基线含当前动作自己的回报，就不能直接套用上面的零均值证明。

## 4. 常见陷阱与工程洞察

> [!WARNING]
> Observation Masking 去掉的是预测目标，不是对日志的注意力。后续动作的损失仍能通过日志的表示反传。掩码要对齐**目标 token**，而非前一位的 logits。

> [!TIP]
> 分清三类失败。证据齐全却从不成功，先查成功路径的覆盖率；两种故障看起来一样却要反向修复，先补观测；正确排查因最后改错而受罚，再考虑细化信用分配。

> [!NOTE]
> 固定的计划、执行、复核流程能扶稳弱策略，也可能禁止它立刻回退。隔离和安全约束必须保留，排查顺序则尽量让策略自己学。

## 5. 动手练习与自测

[31_agentic_rollout.py](../../../exercises/31_agentic_rollout.py) · [测试](../../../tests/test_31_agentic_rollout.py) · [参考实现](../../../reference/31_agentic_rollout.py)

在 `collect_rollout` 中，先对 `max_turns < 1` 抛出 `ValueError`，再重置一次。策略接收不可变的完整历史，最后一次转移也要保留。任一结束标志或预算上限都应停止；真实终止优先，否则耗尽预算算截断。只使用提供的内存对象。

`action_mask` 返回布尔型 `[B,T]`：角色 `[0,1,2,1,3]` 应得到 `[False,True,False,True,False]`（控制、动作、工具、采样 EOS、填充）。

```bash
bash run-test 31
```

1. 为什么即时奖励为零的读取操作能改变下一步最优动作？
2. 若策略能额外看到历史中没有记录的隐藏文件，推导中哪一步不再成立？

## 6. 延伸阅读与导航

[ReAct](https://arxiv.org/abs/2210.03629) · [REINFORCE](https://people.cs.umass.edu/~barto/courses/cs687/williams92simple.pdf) · [ALGORITHMS.md](../../../ALGORITHMS.md)

[上一章 · 17](../part2-post-training/ch17_rl_systems_infra.md) · [下一章 · 19](ch19_agentic_environments.md)
