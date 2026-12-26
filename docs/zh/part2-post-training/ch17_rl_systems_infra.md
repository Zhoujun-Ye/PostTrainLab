**简体中文** · [English](../../en/part2-post-training/ch17_rl_systems_infra.md) · [返回教程目录](../README.md) · [返回仓库主页](../../../README.md)

# 第 17 章 · 后训练系统：Rollout Engine、Async RL 与沙箱

## 1. 本章导读与核心问题

同一份权重，采样时记录的 token 概率是 0.10，训练时重算却是 0.15。此时还没有更新，差异从哪来？要回答这个问题，需要跟着一条轨迹走完系统，分清**哪一版参数、哪一个引擎、哪一种采样分布**。

## 2. 直觉与图解

```mermaid
flowchart TD
    A["1. Rollout Engine: vLLM / SGLang"] --> B["2. Verifier or reward model"]
    A <--> E["Sandbox: tool calls and observations"]
    B --> C["3. Actor, reference and critic forward passes"]
    C --> D["4. Backward, gradient sync and AdamW"]
    D -.-> F["Reshard and broadcast weights"]
    F -.-> A
```

1. 推理引擎按版本 $k-\tau$ 自回归采样，记录动作、实际行为 log-prob 和版本。工具观察进入下一步上下文，但不是策略动作。
2. 验证器或 RM 给轨迹评分。测试执行可能卡在 CPU、磁盘或远程调用上。
3. 训练端整段前向，按需计算参考 log-prob、生成快照的训练端 log-prob 和评论家 $V_\phi(h_t)$，再估计优势。
4. 在动作位置计算策略和适用的价值损失，反传、跨卡同步、更新至 $k+1$，再把新权重送回推理端。

假设四条轨迹长度为 100、100、100、1700。平均为 500，但等速同步解码要等 1700 步，最后 1600 步只剩一条。优化平均长度未必解决尾部等待。

## 3. 核心数学与算法

### 先算显存，再选并发

Decode 每步每条只生成一个 token，小批量下近似矩阵向量乘，反复从 HBM 读取权重与 KV，常受带宽限制。增加活跃批量能摊薄权重读取成本。Prefill 和训练能并行处理整段，用大矩阵乘提高计算利用率，代价是激活和训练状态占用显存。

对 L 层、H 个 KV 头、头维度 d、长度 S、并发 B、每元素 b 字节，键和值各一份：

$$
M_{\mathrm{KV}}=2LHdSBb.
$$

用 GQA 的 KV 头数而非查询头数。取 $L=32,H=8,d=128,S=8192,b=2$，一条就要 1 GiB，32 条要 32 GiB，尚未计权重或共享前缀。长度翻倍，固定缓存预算下并发约减半。

混合精度 AdamW 每个参数的 BF16 权重与梯度各 2 字节，FP32 主权重和一、二阶矩各 4 字节。设参数量 $\Phi$，数据并行数 N：

$$
M_{\mathrm{train}}=(2+2+4+4+4)\Phi+M_{\mathrm{act}}.
$$

| 分片方式 | 每卡静态字节 |
|---|---|
| ZeRO-1 | $4\Phi+12\Phi/N$ |
| ZeRO-2 | $2\Phi+14\Phi/N$ |
| ZeRO-3 / FSDP | $16\Phi/N$ |

依次分片优化器状态、再加梯度、再加参数。表中不含激活与临时通信缓冲区，不能直接当峰值。

### 如何填满推理与训练流水线

教材给出的典型 rollout 耗时占比为 60% 到 85%。先按阶段实测，再选优化手段：

- **Continuous batching** 在每个解码步补入新请求。**Chunked prefill** 将长提示切块穿插解码，避免单次预填充阻塞整批。
- **PagedAttention** 用块表把连续逻辑位置映射到不连续显存页，减少预分配碎片，分叉时写时复制。**RadixAttention** 用前缀树复用 KV，同一 GRPO 组的提示只需预填充一次，多轮历史也能复用。

训练端的五个并行维度解决不同问题：

| 维度 | 切分与代价 |
|---|---|
| DP / FSDP | 不同数据；逐层 AllGather 参数，ReduceScatter 梯度 |
| TP | 按行列拆线性层，层内 AllReduce，适合高速互联 |
| PP | 按层分 P 段，M 个微批次，简单均衡调度的气泡比例 $(P-1)/(P-1+M)$ |
| CP | 每卡保留 $S/N_{\mathrm{CP}}$ 个位置，环传 KV 与注意力计算重叠 |
| EP | 分布 MoE 专家，All-to-All 派发 token |

将变长轨迹打包可少算 padding，但要用分块对角因果掩码隔离轨迹。激活检查点用反向时重算前向来换显存。

### 从同步切换到 Async RL

**共置**让同一批 GPU 轮流生成和训练。生成前把优化器状态与梯度卸载到 CPU，训练前释放 KV 池。训练分片和推理 TP 布局可能不同，需收集、重排并融合 QKV 或 MLP 权重，及时释放中间缓冲，避免额外整模副本。

**分离部署**用队列重叠生成与学习，每步或每 K 步通过 NCCL/RDMA 广播权重。让 $R_{\mathrm{gen}}\approx R_{\mathrm{train}}$，两边用相同的 token 吞吐口径。生产太慢，学习端等数据；生产太快，队列里的样本越来越旧。

```text
producer: tag actions with version and behavior logp; enqueue
learner:  check lag; reject stale data or apply backpressure
          replay accepted traces; update; broadcast on schedule
worker:   pause long generations at sync; resume with new version
```

### 一个比率，两种偏差

同一前缀和动作，记 $n=\pi^{\mathrm{train}}_ {\theta_k}$，$o=\pi^{\mathrm{train}}_ {\theta_{k-\tau}}$，$b=\pi^{\mathrm{infer}}_ {\theta_{k-\tau}}$ 为对应的已选动作概率。乘除同一个正数 o：

$$
\rho=\frac{n}{b}=\underbrace{\frac{n}{o}}_ {\text{policy lag}}\underbrace{\frac{o}{b}}_{\text{engine mismatch}},
\qquad
\log\rho=(\log n-\log o)+(\log o-\log b).
$$

开头的例子若当前概率变为 0.18，Off-Policy Lag 对应 1.2，引擎偏差为 1.5，合计 1.8。同步时第一项比率回到 1，但第二项不一定。

Truncated Importance Sampling（TIS）只对引擎修正设上限 c。令 $r=n/o$，$\bar{r}=\min(1+\epsilon,\max(1-\epsilon,r))$，动作掩码为 m：

$$
w=\mathrm{sg}(\min(c,o/b)),\qquad
\mathcal{L}=-\frac{\sum_{i,t}m_{it}w_{it}\min(r_{it}A_{it},\bar{r}_ {it}A_{it})}{\sum_{i,t}m_{it}}.
$$

例如 $c=1.3,\epsilon=0.1,A=1$，增益为 $1.3\times1.1=1.43$，直接裁总比率只得 1.1。截断用偏差换方差控制，不能把整条旧轨迹变成新策略样本。

## 4. 常见陷阱与工程洞察

> [!WARNING]
> 即使 $\tau=0$，Training-Inference Mismatch 仍可能来自浮点归约顺序、FP8/INT8 权重或 KV 量化、批次变化触发的 MoE 路由切换，以及 top-k 或 top-p 截断后重新归一化。记录实际采样分布的 log-prob。被截掉的动作没有采样支持，重加权无法凭空恢复。

> [!NOTE]
> 用 $\tau_{\max}$ 限制陈旧度。若长轨迹中途换权重，整条只记最后一个版本会掩盖早期动作的滞后。按动作或分段保留来源，并分别监控两部分 log 比率。

> [!TIP]
> 不可信代码应在隔离容器或微虚拟机内运行，限制 CPU、内存、文件系统、网络和时长。用写时复制快照分叉环境。工具等待期间保留或卸载 KV，释放解码槽给其他轨迹。CPU 测试与 GPU 评审分池排队，按各自延迟扩容。

## 5. 动手练习与自测

- 主练习 [29_rollout_correction.py](../../../exercises/29_rollout_correction.py) · [测试](../../../tests/test_29_rollout_correction.py) · [参考实现](../../../reference/29_rollout_correction.py)
- 主练习 [30_off_policy.py](../../../exercises/30_off_policy.py) · [测试](../../../tests/test_30_off_policy.py) · [参考实现](../../../reference/30_off_policy.py)

三组输入 `new, old, rollout` 是 `[B,T]` 的已选 log-prob，不是概率。布尔 `mask` 同形。

- `token_tis_weights`：只用 `old - rollout` 取指数，只设正上界，不设下界、不拒绝，屏蔽位置为零，结果脱图。
- `log_ratio_parts`：返回 `new - old.detach()` 和脱图的 `old - rollout`，无效处均清零，检查两项之和。
- `corrected_ppo_loss`：只裁滞后比率，乘冻结的 TIS 权重，除以有效动作数而非权重和。只让 `new` 求导，全空返回可导零。

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 29
POSTTRAINLAB_TARGET=exercises bash run-test 30
```

**自测**

1. 队列清空后两个 log 比率哪个仍可能不为零？怎样隔离原因？
2. 为什么继续增加生成卡数可能让训练拿到更旧的数据？

## 6. 延伸阅读与导航

[算法索引](../../../ALGORITHMS.md)

[上一章: 16](ch16_rewards_verifiers.md) · [下一章: 18](../part3-agentic-rl/ch18_agentic_pomdp.md)
