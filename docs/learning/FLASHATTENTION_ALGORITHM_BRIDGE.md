# FlashAttention Algorithm Bridge

## Purpose

本文件记录 learner 在 Phase 2 主线之外完成的 FlashAttention 算法预备学习，并明确它未来如何接回 MSA mature execution 路线。

它不是新的 Phase 2 chapter，也不改变当前 active/prepared 状态。当前课程状态仍只以：

```text
docs/course_context/CURRENT_STATE.md
```

为准。

## Current status

```text
FlashAttention algorithm understanding: initial bridge complete
implementation / kernel evidence: not started
course progression impact: none
```

当前结论：

> FlashAttention 可以视为已经完成“算法层初步理解”。后续不继续把它当独立理论章节扩展，而是在 Phase 3 的 Triton / GPU execution 中边实现边深化。

## What is already understood

### 1. Forward tiling and data lifetime

对一个 Query tile 与一个 K/V tile：

```text
Q_i, K_j, V_j
-> S_ij = Q_i K_j^T
-> tile-local softmax statistics
-> tile-local value contribution
-> update running state
```

已理解：

- tile 是当前放入片上工作集的小矩阵块，而不是新的 Attention 数学对象；
- 完整 `S` / `P` 不需要 materialize 到 HBM；
- `S_ij`、局部指数概率、局部 numerator 都属于 tile-local transient data；
- 跨 tile 只保留少量 running state。

FA1 视角：

```text
m, l, O
```

FA2 更直接的状态视角：

```text
m, l, acc
```

其中 `acc` 是未归一化的 value-weighted numerator。每个 tile 更新：

```text
m_new   = max(m_old, m_tile)
alpha   = exp(m_old  - m_new)
beta    = exp(m_tile - m_new)

l_new   = alpha * l_old + beta * l_tile
acc_new = alpha * acc_old + beta * acc_tile
```

全部 tile 结束后：

```text
O = acc / l
```

已理解 FA2 的一个核心简化：中间不需要反复把 running numerator 归一化成真实 `O`；最后统一 normalization 即可。

### 2. Memory / IO viewpoint

已建立以下 execution intuition：

```text
large persistent data:
  Q / K / V / final O / small row statistics

tile-local transient data:
  S_ij / P_ij-like tile / temporary numerator
```

算法价值不只是减少显存占用，而是避免完整 `N x N` 中间矩阵在 HBM 反复 materialize / reload。

当前只建立了算法级 IO 心智模型；shared memory / register / warp / occupancy / async pipeline 仍属于后续 GPU 实践内容。

### 3. Backward tiling and recomputation

标准 Attention backward：

```text
O = P V
-> dV = P^T dO
-> dP = dO V^T

P = softmax(S)
-> dS_ij = P_ij * (dP_ij - D_i)

S = Q K^T
-> dQ = dS K
-> dK = dS^T Q
```

关键 row scalar：

```text
D_i = sum_j P_ij dP_ij
    = dO_i · O_i
```

已理解该恒等式的意义：原本看似需要整行 `P / dP` 的 softmax-backward reduction，被压缩成每个 query 行一个小标量，因此局部 `dS_ij` 可以 tile-local 计算。

FlashAttention backward 的当前心智模型：

```text
recompute S_ij
-> reconstruct P_ij from forward row statistics
-> dV_j += P_ij^T dO_i
-> dP_ij = dO_i V_j^T
-> dS_ij = P_ij * (dP_ij - D_i)
-> dQ_i += dS_ij K_j
-> dK_j += dS_ij^T Q_i
-> discard S_ij / P_ij / dP_ij / dS_ij
```

因此：

- `S_ij`：重算，当前 tile 用完即释放；
- `P_ij`：重建，当前 tile 用完即释放；
- `dP_ij`：只服务当前 `dS_ij`；
- `dS_ij`：只服务当前 `dQ / dK`；
- `dQ_i` 沿 Key-tile 方向累加；
- `dK_j / dV_j` 沿 Query-tile 方向累加。

### 4. Version-level awareness

当前只保留足够的版本定位，不提前进入硬件细节：

```text
FA1:
  IO-aware tiling + online softmax + recomputation

FA2:
  reduce non-matmul work
  maintain unnormalized output accumulator
  improve work partition

FA3:
  Hopper-specific asynchronous overlap / scheduling
  deferred until GPU execution knowledge is ready
```

FA3 及以后暂不作为独立理论任务。

---

## How this connects back to MSA

### Phase 2 — do not rewrite the Reference

Phase 2 仍负责：

```text
learned routing semantics
+ training ownership
+ warmup / switch / resume
+ tiny routing learning evidence
```

不因为已经理解 FlashAttention 而提前把 transparent PyTorch sparse Main 改成 tiled / fused execution。

原因：

```text
transparent Reference = correctness Oracle
mature tiled kernel    = later execution path
```

当前 Reference 的显式 materialization、Python-level transparency 或低效率可以继续保留，只要有利于 correctness 审计。

### P3-C01 — GPU model / profiler

2026-10-20 课程交接补充：P2 的单层/多层训练样本、support、checkpoint 与 BF16
低 margin 案例将作为 P3 execution 回归输入。各章对应验证问题见
[训练到执行阶段计划](P2_TRAINING_TO_P3_PLAN.md)的“交给 P3 的内容”。
跨阶段路线现采用 [已批准 AI Infra 课程](AI_INFRA_CURRICULUM.md)；
四层完整训练回访在高效 backend 后进行，不是 P3 的前置硬门槛。
本桥接不激活 P3，也不替代届时的 task card。

第一次把当前算法理解映射到真实执行成本：

- HBM traffic；
- kernel launch；
- shared memory / register；
- Tensor Core vs non-matmul work；
- tile size 与 reuse。

这里的目标是建立硬件 execution model，而不是重新讲 online softmax 数学。

### P3-C02 — Triton reduction / online softmax bridge

该章不再从头教授 FlashAttention 数学。

直接把已理解的：

```text
m / l / acc
```

映射为 Triton program state，并学习：

- program ownership；
- tile load；
- masked lane；
- FP32 reduction / accumulator；
- final normalization；
- parity evidence。

### P3-C03 — Index BlockMax kernel

这里吸收的是 FlashAttention 的 execution principle，而不是 softmax 公式：

```text
produce score tile
-> immediately reduce to BlockMax
-> discard score tile
```

避免为 Index Branch materialize 完整 token-score matrix，仅让真实消费者所需的 reduction 结果跨边界。

### P3-C04 — first MSA × FlashAttention bridge

Dense FlashAttention：

```text
Q tile
-> scan K/V tile 0,1,2,3,...
```

MSA Sparse Main：

```text
Q tile
-> read selected block_ids
-> scan only selected K/V tiles
```

online-softmax running state仍然是：

```text
m / l / acc
```

真正新增的问题是 sparse metadata、irregular load、causal/valid support 与 locality。

### P3-C05 — Kernel Design & Physical Optimization

原设计把 group-fused Main 放在 C05；实际 C04 已采用同组 query heads 共用 selected K/V tile、各自维护 m/l/acc 的路径，并通过 fixed/dynamic/full-support 范围内的验证。C05 不重复该实现：在冻结 C04 基线上补齐明确的 GQA 复用配对证据，并由 learner 自主拆解、设计和实现结构性优化，验证 O/LSE、物理执行、资源、延迟及归因。具体 patch 在备课/设计中确定，不预设收益。正式范围见 [课程总纲](AI_INFRA_CURRICULUM.md)。

### P3-C06 — Hybrid Autograd

当前 backward 理解作为设计依据：

- forward kernel 不保存完整 `P`；
- backward 可通过 recomputation 重建局部概率；
- 第一版允许 reference / PyTorch backward 作为 correctness bridge；
- 不提前要求完整 production backward kernel。

### P5-C02 — Later custom GPU backward

P4 先学习增量推理与状态管理；P5-C01 reverse metadata 后，真正进入手写 sparse backward 时，再展开：

- selected-support reconstruction；
- GQA gradient ownership；
- `dQ` 横向累加；
- `dK / dV` 多 Query 来源累加；
- sparse support 外梯度；
- atomic / ownership / reduction scheduling。

---

## Bridge acceptance

该 bridge 当前可视为通过，因为 learner 已能解释：

- 为什么 `1 x 1` tile 会隐藏 row-level online-softmax 细节；
- `2 x 2` tile 中 `m / l / O or acc` 如何更新；
- 哪些量只是片上临时量，哪些必须跨 tile；
- FA1 与 FA2 running-output 表示的差异；
- 为什么 backward 不需要保存完整 `P / dP / dS`；
- 为什么 `D_i = dO_i · O_i` 使 softmax backward 可局部化；
- `dQ` 与 `dK / dV` 的累加方向。

当时（算法 bridge 收口时）尚未证明：

- Triton/CUDA implementation correctness；
- A4000 上真实 IO / occupancy / kernel performance；
- sparse selected-block execution 的 locality；
- production backward scheduling。

2026-11-18 更新：P3-C02 已完成 learner-owned dense FA2 forward 与 A4000 IR/资源/性能比较；P3-C04 已完成 group-fused sparse forward、动态 producer 集成与代表性性能调查。实际证据及边界分别见 [C02 HANDOFF](../course_context/courses/phase3/C02/HANDOFF.md) 与 [C04 HANDOFF](../course_context/courses/phase3/C04/HANDOFF.md)。上述历史未证列表不再表示当前进度；主动结构优化留 P3-C05、hybrid 集成留 P3-C06、GPU sparse backward 留 P5-C02。仍不宣称任意 shape、dtype 或 production 性能。

## Resume rule

后续调用 FlashAttention 机制时，不再重新从公式起点教学；复用已完成的 GPU evidence。

默认从：

```text
algorithm is understood
-> map m/l/acc and tile lifetime to Triton / GPU execution
```

开始；只有实现暴露真实概念缺口时，再局部回到算法层。
