**简体中文** · [English](../../en/part3-agentic-rl/ch19_agentic_environments.md) · [返回教程目录](../README.md) · [返回仓库主页](../../../README.md)

# 第 19 章 · 交互环境与可验证任务

## 1. 本章导读与核心问题

两个智能体拿到同一条工单。第一个写完补丁却超时了。第二个在同一目录启动，一行没改就通过了测试。**奖励到底衡量了什么？** 重置不彻底，即使测试完全准确，也会把功劳记到错误的行为上。

一个可验证环境（Verifiable Environment）要让动作能改变结果，观测能指导决策，不同尝试的得分可以比较。先扩题量再检查这些条件，错误也会一起放大。

## 2. 直觉与图解

```mermaid
flowchart TD
 S["冻结快照"] --> W["独立可写的 Sandbox"]
 W --> A["智能体动作"] --> E["在工作区执行"]
 E --> O["退出码与诊断"] --> A
 E --> F["终态与轨迹"] --> V["隔离的验证器"]
 H["隐藏测试与参考数据"] --> V --> R["通过或失败"]
```

从得分逆着箭头看：提交可以改变被评判的文件，却不能改评分标准。一次有用的失败会说 `column user_id missing`，而不只说 `failed`。这能缩小下一次查询范围，又不必泄露隐藏答案。

领域 | 如何取证 | 独立核验 | 期望行为
---|---|---|---
编程 | 搜文件、修改、运行测试 | 隐藏集成测试 | 检验调试假设
研究 | 搜索、抓取、计算 | 精确答案或逐项核对引用 | 多跳交叉验证
系统与工具 | GUI、API、SQL | 数据库、DOM 或文件差异 | 纠错且不误改其他状态

## 3. 核心数学与算法

### 五项约定

$$
\mathcal{I}=(x,s_0^{\mathrm{env}},\mathcal{T}_ {\mathcal{E}},
\mathcal{O}_{\mathcal{E}},V),\qquad V(s_T^{\mathrm{env}},\tau)\in\lbrace0,1\rbrace.
$$

指令和快照确定起点。转移核描述什么变了，观测核描述看到了什么。两者未必同步：数据库写入可能成功了，但回复超时。

1. 核验真实结果，不能把“已完成”当证据。
2. 拆分 $s=(s^{\mathrm{work}},s^{\mathrm{ver}})$。隐藏评分数据不可读，每个允许的动作还要满足下面的写保护条件。
3. 低成本地把 $G$ 次尝试重置到相同快照，另行控制或记录外部随机性。
4. 诊断信息要足以区分可恢复的错误。
5. 工具应提供题面没有、又能影响最优决策的信息。若查询只回显题面，策略很难学到何时值得排查。

$$
\mathcal{T}_{\mathcal{E}}((s')^{\mathrm{ver}}=s^{\mathrm{ver}}\mid s,a)=1
\qquad \forall a\in\mathcal{A}.
$$

### 评分噪声怎样改变梯度

假设误判率只取决于真实二元结果 $R^{\star}$：成功被判失败的概率为 $\alpha$，失败被判成功的概率为 $\beta$。给定轨迹，可以把两种情况写在一起：

$$
q=\mathbb{E}[\tilde{R}\mid\tau]=(1-\alpha)R^{\star}+\beta(1-R^{\star})
=(1-\alpha-\beta)R^{\star}+\beta.
$$

记 $S=\nabla_\theta\log P_\theta(\tau\mid x)$。因为 $\sum_\tau\nabla_\theta P_\theta(\tau\mid x)=\nabla_\theta 1$，得分向量均值为零。先对评分器的随机性取平均：

$$
\mathbb{E}[\tilde{R} S]=\mathbb{E}[qS]
=(1-\alpha-\beta)\nabla_\theta J^{\star}+\beta\mathbb{E}[S]
=(1-\alpha-\beta)\nabla_\theta J^{\star}.
$$

$$
\mathrm{Var}(\tilde{R}\mid\tau)=q(1-q)
=\alpha(1-\alpha)R^{\star}+\beta(1-\beta)(1-R^{\star}).
$$

取 $\alpha=0.2,\beta=0.1$，真实通过率从 0.4 升至 0.6，观测值却只从 0.38 升至 0.52。差距缩到七成，单次评分仍有波动。若 $\alpha+\beta=1$，信号消失；若超过 1，方向反转。

### 用执行结果筛题

挖掘历史补丁时，在两个快照上分别跑两套测试。新增测试要暴露原缺陷（`FAIL_TO_PASS`），原有回归测试要一直通过（`PASS_TO_PASS`）。修复前就通过的新测试无法证明修复有效。

$$
(V_{\mathrm{new}}(s_{\mathrm{pre}}),V_{\mathrm{new}}(s_{\mathrm{post}}))=(0,1),
\quad (V_{\mathrm{reg}}(s_{\mathrm{pre}}),V_{\mathrm{reg}}(s_{\mathrm{post}}))=(1,1).
$$

反向合成可以从唯一答案出发，逐跳移除证据，看能否走捷径；也可以给通过测试的代码引入语义错误，按失败日志写工单。开放任务既要核对必改项，也要核对不该动的部分；文章评分则要为每条标准找到证据。

## 4. 常见陷阱与工程洞察

> [!WARNING]
> 若长解更容易超时，误判率就依赖轨迹，不能再把偏移一概当成常数，策略可能因此偏爱短解。上面的推导针对原始奖励梯度，不能直接套到任意标准化优势上。

> [!TIP]
> 先对同一份提交重复评分，再从新快照回放相同动作。前者单查评分器，后者还检查重置与工具行为。

## 5. 动手练习与自测

[32_agentic_step.py](../../../exercises/32_agentic_step.py) · [测试](../../../tests/test_32_agentic_step.py) · [参考实现](../../../reference/32_agentic_step.py)

`agentic_step` 是独立的 CPU REINFORCE 更新，不是组算法。预算小于 1 时抛出 `ValueError`。重置一次，无梯度采样。输入完整 `[1,L]` 历史，用末位 logits 得到概率，调用 `torch.multinomial(probs, 1, generator=generator)`。动作 0 是普通动作，不代表结束。保留最后的观测，遇终止、截断或预算耗尽就停。

对 $K$ 个动作，即使截断也令尾值为零。用整条历史做一次可求导的 teacher forcing：在 `[o0,a1,o1,a2,o2]` 中，位置 0、2 的 logits 预测位置 1、3 的动作。概率、得分和损失用 float32。

$$
G_{K+1}=0,\quad G_k=r_k+\gamma G_{k+1},\qquad
L=-\sum_{k=1}^K G_k\log\pi_\theta(a_k\mid h_k).
$$

反传前清梯度，更新一次，返回脱离计算图的历史 `[1,2K+1]`、回报 `[K]` 和更新前标量损失。不要导入其他练习。

```bash
bash run-test 32
```

1. 为什么只读的隐藏测试文件仍可能泄题？
2. 期望梯度为零时，评分器还能产生有成有败的组吗？举一组误判率。

## 6. 延伸阅读与导航

[ReAct](https://arxiv.org/abs/2210.03629) · [REINFORCE](https://people.cs.umass.edu/~barto/courses/cs687/williams92simple.pdf) · [ALGORITHMS.md](../../../ALGORITHMS.md)

[上一章 · 18](ch18_agentic_pomdp.md) · [下一章 · 20](ch20_agentic_selfplay_worldmodels.md)
