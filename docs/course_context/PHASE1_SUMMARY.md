# PHASE1 SUMMARY

> **FROZEN PHASE HANDOFF（2026-11-20 治理注记）**：本文件保存 Phase 1 当时的技术结论、证据和未证边界，不是当前动态状态或待执行 checklist；正文不因后续 P2/P3 完成而倒填。当前路线与 active task 只读 [CURRENT_STATE](CURRENT_STATE.md) 和 [正式课程](../learning/AI_INFRA_CURRICULUM.md)，个人学习行为、能力边界及保持待验事项另见 [Phase 1 Learning Retrospective](PHASE1_LEARNING_RETROSPECTIVE.md)。

## 学会了什么

1. 建立并冻结 `raw block selection -> effective causal token support -> Main execution` 的语义边界；raw block metadata 与 causal 后的 token support 不再混用。
2. 理解并实现 masked-dense GQA Oracle：完整 `N x N` score 上用 support mask 表达稀疏语义，作为独立 correctness Oracle。
3. 理解并实现 gathered sparse Reference：从 support 只 gather 实际选中的 K/V token，在 selected-key 轴上完成 QK、softmax、LSE 和 PV。
4. 完成 fixed-selection backward 的数学与透明实现，覆盖 `dV -> dP -> dS -> dQ/dK`、GQA group accumulation、selected K/V scatter-add，以及可选 LSE gradient 路径。
5. 建立 shape / semantic-axis ledger，区分 global grouped tensor、当前 row、selected support 等局部布局，并能用它恢复 forward/backward 数据流。
6. 建立 FLOPs / bytes / arithmetic intensity 的统一账本，并明确 sparsity 减少 Main 数学与数据搬运并不自动提高 arithmetic intensity。
7. 明确数学 GQA KV sharing 与物理实现的差别：只有实现真正复用共享 K/V，GQA 才产生预期 IO 优势；`repeat_interleave` 物化会削弱这一点。
8. 学会区分 CUDA Event latency、Profiler Self CPU/CUDA time 与 Perfetto/timeline span 的证据边界，并能用 kernel launch、DtoH、同步、动态 shape、tiny kernels 解释透明 Reference 的执行开销。
9. 建立 evidence-driven workflow：hand case、independent Oracle、property/boundary tests、manual backward vs autograd、CUDA Event、Profiler 各自回答不同问题。
10. 建立阶段边界意识：透明 Reference 即使很慢也继续作为 correctness Oracle；vectorization/fusion/kernel optimization 不反向污染 Phase 1 语义基线。

## 本地实现

- frozen Phase 1 commit：`26ecbf12796eb47ab65e81d8a723a72484fb367a`（`Freeze Phase 1 GPU evidence`）
- Gate tag：未单独创建；以上 frozen commit 与 `docs/course_context/P1_C05_FREEZE.md` 为 Phase 1 权威冻结点。
- 主要模块：
  - `src/msa_lab/contracts/support.py`
  - `src/msa_lab/reference/masked_dense.py`
  - `src/msa_lab/reference/gathered_sparse.py`
  - `src/msa_lab/reference/gathered_sparse_backward.py`
  - `benchmarks/reference/benchmark_forward.py`
- 保留的 Reference / fallback：
  - masked-dense：semantic Oracle；
  - gathered sparse：selected-only transparent forward Reference；
  - gathered sparse backward：fixed-selection transparent manual-gradient Reference；
  - dense SDPA baseline：稳定 dense GQA 对照，但当前实现会物化 expanded query heads。

## 关键证据

- tests：Phase 1 freeze 时 50 个 acceptance cases、13 个 debugger cases、14 个 stable tests 通过；source/benchmark compile checks 通过。
- numerical / gradient：masked-dense 与 gathered O/LSE 等价；manual fixed-selection backward 对 autograd / semantic Oracle 通过，并保持 selection 外梯度语义。
- training：Phase 1 不训练 learned router；训练闭环、routing supervision、warmup/sparse state 留到 Phase 2。
- benchmark / profile：固定 A4000 FP32 tiny case 中，Ksel=2 时 gathered Main 理论 FLOPs 约为 masked-dense 的 `1/2.65`，但透明 gathered Reference 仍更慢；Profiler 显示大量 Python row control、dynamic indexing、DtoH/sync、tiny MM 和 kernel gaps。
- limitations：这些证据只描述 RTX A4000 上的小型 FP32 transparent References，不能证明 production sparse speed、large-N/low-precision 行为、理想 GQA KV reuse、packed scheduling 或 Triton/CUDA kernel 质量。

## 下一Phase继续有效的合同

### Shape / GQA

```text
Q Main  [B,N,Hq,D]
K/V     [B,N,Hkv,D]
G       = Hq // Hkv
```

Main query heads 按连续 group 映射到 KV heads；数学共享与物理 materialization 必须分开描述。

### Selection / support

```text
raw selected block IDs
-> block token interval
-> sequence clipping
-> causal intersection
-> effective token support
-> Main execution
```

- future-only block 可作为 semantic no-op，只要该 row 仍有有效 support；
- effective support 为空必须拒绝；
- raw selection storage order 不定义 attention 数学；
- Phase 2 canonical selection adapter 不能反向改变 Phase 1 support 语义。

### Main semantics

- masked-dense 与 gathered 必须在相同 effective support 上产生等价 O/LSE；
- softmax / LSE 归一化轴始终是当前可见 key/support 轴；
- gathered Reference 继续作为 Phase 2 Main consumer / Oracle，不为性能重构。

### Gradient / ownership

- Phase 1 backward 是 fixed-selection backward：selection metadata 本身不求导；
- selected K/V 的局部梯度需要按 GQA group/query 累加并写回原 K/V 布局；
- Phase 2 新增的 routing KL / detach ownership 不应改变上述 Main gradient semantics。

### dtype / device / API

- Reference 以显式 shape、dtype、device contract 为先；temporary metadata/tensor device 必须与输入语义一致；
- low-precision production robustness 未在 Phase 1 Gate 中完成，不应假装已经验证。

### 测量口径

```text
CUDA Event -> end-to-end device latency sample
Profiler table -> operator/runtime/kernel cost attribution
Perfetto/timeline -> temporal ordering and host/device gaps
```

三者不能互相替代。

## 重要失败与经验

- gathered sparse 理论上显著少算，但透明 Python Reference 实际比 dense/masked 更慢；这改变了“FLOPs 少就应该更快”的直觉，并直接形成 Phase 2 不做 Reference optimization、Phase 3 才做 production execution 的边界。
- Profiler 不是几个新参数，而是一整套新的 execution-observation domain；一次引入 schedule、stack、trace、memory 等过多概念会明显抬高学习门槛。
- C04 表明数学理解与 PyTorch 实现熟练度并不同步；数学步骤需要和 tensor / code 小步对应，但 whole backward/module map 必须持续可见。
- learner-first 有效，但不等于 blank-page-first；遇到 API、tensor decomposition、codebase integration 或新工具域时，应提供最小必要 bridge。
- learner 自己重写关键中文注释有明显价值：高质量注释用于保存 `math <-> tensor semantics <-> PyTorch operation <-> syntax` 的对应，而不是逐行复述代码。

## 未解决问题

- 不阻塞：
  - production low precision；
  - large-N behavior；
  - ideal GQA KV reuse；
  - vectorized/padded surrogate；
  - profiler 独立分析熟练度。
- 下一入口必须处理：
  - support 不再由外部固定，而是由 Index Branch 产生；
  - Index token relevance 与 causal BlockMax；
  - 后续 Top-k / current-local / canonical selection。
- 创新候选：
  - hierarchical index；
  - selected-support KL blind-spot repair；
  - cluster/local hierarchical combine；
  - communication-aware routing；
  - hot/cold hybrid；
  - heterogeneous Attention-MoE / information-access experts。
  这些均不属于 Phase 2 C01 的实现任务。

## 下一Phase

- Phase：`P2 — learned routing and training semantics`
- 第一学习块：`P2-C01 — Index Branch + causal token score + BlockMax`
- 本地分支：`learn/phase2`
- 上传 packet：`02_PHASE_PACKETS_P2.zip`

Phase 2 的核心路线为：

```text
C01 Index/BlockMax
-> C02 Selection
-> C03 one-layer MSA
-> FORWARD HALF CLOSED
-> C04 routing KL / ownership
-> C05 warmup / exact resume
-> C06 tiny routing training
-> GATE-P2

post-Gate optional:
C07 Dense -> MSA transfer / CPT
```
