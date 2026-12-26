[简体中文](../../zh/part2-post-training/ch17_rl_systems_infra.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 17 · Post-Training Systems: Rollout Engines, Async RL and Sandboxes

## 1. Overview & Core Question

The sampler records a token probability of 0.10. The trainer recomputes 0.15 with identical weights, before a single update. Where did the difference come from? Follow a trajectory through the system and track **which checkpoint, which engine and which sampling distribution** produced each number.

## 2. Intuition & Visual Walkthrough

```mermaid
flowchart TD
    A["1. Rollout Engine: vLLM / SGLang"] --> B["2. Verifier or reward model"]
    A <--> E["Sandbox: tool calls and observations"]
    B --> C["3. Actor, reference and critic forward passes"]
    C --> D["4. Backward, gradient sync and AdamW"]
    D -.-> F["Reshard and broadcast weights"]
    F -.-> A
```

1. Decode autoregressively at version $k-\tau$. Record actions, actual behavior log-probs and versions. Tool observations enter the next context but are not policy actions.
2. A verifier or RM scores the trajectory. Tests can bottleneck on CPU, disk or remote calls.
3. Full-sequence passes compute reference log-probs, training-side log-probs at the generating snapshot and optional critic values $V_\phi(h_t)$ for advantage estimation.
4. Compute policy and applicable value losses on actions, backpropagate, synchronize gradients across ranks, update to $k+1$ and return weights to inference.

For lengths 100, 100, 100 and 1700 the mean is 500, yet equal-speed synchronous decoding waits 1700 steps. Only one sequence remains for the last 1600. Reducing the mean need not fix that tail.

## 3. Core Mathematics & Algorithm

### Budget Memory Before Choosing Concurrency

Decode emits one token per sequence per step. Small batches resemble matrix-vector products, repeatedly reading weights and KV from HBM, often limited by bandwidth. More active sequences amortize weight reads. Prefill and training process whole sequences with large matrix multiplications, using more compute but needing capacity for activations and training state.

For L layers, H KV heads, head dimension d, length S, concurrency B and b bytes per element, count both keys and values:

$$
M_{\mathrm{KV}}=2LHdSBb.
$$

Use KV heads, not query heads, for GQA. With $L=32,H=8,d=128,S=8192,b=2$, one sequence costs 1 GiB and 32 cost 32 GiB before weights or prefix sharing. Doubling length roughly halves concurrency at fixed cache capacity.

For mixed-precision AdamW, BF16 weights and gradients cost 2 bytes each. FP32 master weights and two moments cost 4 each. With $\Phi$ parameters and N data-parallel ranks:

$$
M_{\mathrm{train}}=(2+2+4+4+4)\Phi+M_{\mathrm{act}}.
$$

| Sharding | Static bytes per rank |
|---|---|
| ZeRO-1 | $4\Phi+12\Phi/N$ |
| ZeRO-2 | $2\Phi+14\Phi/N$ |
| ZeRO-3 / FSDP | $16\Phi/N$ |

Shard optimizer state first, then gradients, then parameters too. Activations and temporary communication buffers are extra, so these are not peaks.

### Keeping Both Pipelines Busy

The textbook gives a typical rollout share of 60% to 85% of elapsed time. Measure each phase before choosing an intervention:

- **Continuous batching** admits new requests as slots free each decode step. **Chunked prefill** interleaves long prompts with decode to avoid stalling the batch.
- **PagedAttention** maps logical blocks to noncontiguous pages, reducing reservation waste and enabling copy-on-write branches. **RadixAttention** indexes KV by prefix, so a GRPO group can prefill its prompt once. Shared dialogue histories also benefit.

Five parallel dimensions solve different training problems:

| Axis | Partition and cost |
|---|---|
| DP / FSDP | Different data; AllGather layer weights and ReduceScatter gradients |
| TP | Split linear layers by rows and columns; intra-layer AllReduce needs fast links |
| PP | Split layers into P stages; with M microbatches a simple balanced schedule wastes $(P-1)/(P-1+M)$ in bubbles |
| CP | Hold $S/N_{\mathrm{CP}}$ positions per rank and overlap ring KV transfers with attention |
| EP | Distribute MoE experts and dispatch tokens via All-to-All |

Packing avoids padding work but requires block-diagonal causal masks to isolate traces. Activation checkpointing trades recomputation during backward for memory.

### From Synchronous Execution to Async RL

**Colocation** time-shares GPUs. Offload optimizer state and gradients to CPU before rollout and release the KV pool before training. Training shards may not match inference TP layouts. Gather, repack and fuse QKV or MLP weights, freeing buffers promptly to avoid a second full model.

**Disaggregation** overlaps generation and learning via a queue. Broadcast weights every step or every K steps over NCCL/RDMA. Aim for $R_{\mathrm{gen}}\approx R_{\mathrm{train}}$ in comparable token units. Too little production starves learners; too much ages queued samples.

```text
producer: tag actions with version and behavior logp; enqueue
learner:  check lag; reject stale data or apply backpressure
          replay accepted traces; update; broadcast on schedule
worker:   pause long generations at sync; resume with new version
```

### One Ratio, Two Discrepancies

For the same prefix and action, denote selected probabilities by $n=\pi^{\mathrm{train}}_ {\theta_k}$, $o=\pi^{\mathrm{train}}_ {\theta_{k-\tau}}$ and $b=\pi^{\mathrm{infer}}_ {\theta_{k-\tau}}$. Multiply and divide by positive o:

$$
\rho=\frac{n}{b}=\underbrace{\frac{n}{o}}_ {\text{policy lag}}\underbrace{\frac{o}{b}}_{\text{engine mismatch}},
\qquad
\log\rho=(\log n-\log o)+(\log o-\log b).
$$

If the current probability becomes 0.18 in our opening example, off-policy lag contributes 1.2 and engine mismatch 1.5, giving 1.8. Synchronization restores the first ratio to one, not necessarily the second.

Truncated Importance Sampling (TIS) applies an upper cap c to the engine correction. Set $r=n/o$, $\bar{r}=\min(1+\epsilon,\max(1-\epsilon,r))$ and use action mask m:

$$
w=\mathrm{sg}(\min(c,o/b)),\qquad
\mathcal{L}=-\frac{\sum_{i,t}m_{it}w_{it}\min(r_{it}A_{it},\bar{r}_ {it}A_{it})}{\sum_{i,t}m_{it}}.
$$

With $c=1.3,\epsilon=0.1,A=1$, gain is $1.3\times1.1=1.43$. Clipping the total ratio instead gives 1.1. Truncation trades bias for variance control; it cannot turn an entire stale trajectory into a fresh sample.

## 4. Pitfalls & Practical Insights

> [!WARNING]
> Even at $\tau=0$, training-inference mismatch can come from floating-point reduction order, FP8/INT8 weights or KV caches, batch-sensitive MoE routing, and top-k or top-p renormalization. Record actual sampling log-probs. Reweighting cannot recover actions excluded from sampling support.

> [!NOTE]
> Bound staleness by $\tau_{\max}$. If weights change mid-generation, a single final version hides lag on early actions. Preserve provenance by action or segment and monitor the two log-ratios separately.

> [!TIP]
> Run untrusted code inside isolated containers or microVMs with CPU, memory, filesystem, network and time limits. Branch environments via copy-on-write snapshots. Retain or offload KV while tools run and lend the decode slot to another trace. Queue CPU tests and GPU judges separately and scale by their respective latencies.

## 5. Hands-On Exercises & Self-Check

- Primary [29_rollout_correction.py](../../../exercises/29_rollout_correction.py) · [Tests](../../../tests/test_29_rollout_correction.py) · [Reference](../../../reference/29_rollout_correction.py)
- Primary [30_off_policy.py](../../../exercises/30_off_policy.py) · [Tests](../../../tests/test_30_off_policy.py) · [Reference](../../../reference/30_off_policy.py)

The `[B,T]` inputs `new, old, rollout` are selected log-probs, not probabilities. The boolean `mask` has the same shape.

- `token_tis_weights`: exponentiate `old - rollout` and apply only a positive upper cap. No floor or rejection. Zero masked entries and detach.
- `log_ratio_parts`: return `new - old.detach()` and detached `old - rollout`, zero invalid entries in both and check their sum.
- `corrected_ppo_loss`: PPO-clip only the lag ratio, multiply by frozen TIS weights and divide by valid action count, not weight sum. Only `new` receives gradients. Return a differentiable zero for an empty mask.

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 29
POSTTRAINLAB_TARGET=exercises bash run-test 30
```

**Self-check**

1. With synchronized weights and an empty queue, which log-ratio can persist and how would you isolate its cause?
2. Why might adding rollout GPUs make training samples older?

## 6. Further Reading & Navigation

[Algorithm Index](../../../ALGORITHMS.md)

[Previous: 16](ch16_rewards_verifiers.md) · [Next: 18](../part3-agentic-rl/ch18_agentic_pomdp.md)
