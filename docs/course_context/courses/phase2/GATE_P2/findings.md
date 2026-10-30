# Gate P2 Findings

## Requirements

- 完成一次证据驱动的 Phase 2 gate review。
- 更新 Router 探案笔记和其他状态/交接文档。
- 本轮不要求重新渲染 PDF。

## Initial findings

- `CURRENT_STATE.md` 已把 C07 标为 complete，Gate P2 是当前唯一动态状态。
- Phase 2 的原始目标是 learned-routing / training-semantics 闭环，不包含 Triton/CUDA、packed metadata、
  fused backward 或 production performance。
- C07 population audit 已补齐此前唯一 gate 缺口；深层、宽度、no-warmup 与同 cadence train/held-out
  recovery 属于明确登记的回访边界，不应重新变成 P2 blocker。

## Completion matrix

| P2 capability | Evidence owner | Gate judgment |
|---|---|---|
| Index score 与 causal BlockMax | C01 contract/tests；`reference/index_blockmax.py` | complete |
| deterministic fixed-budget selection | C02 contract/tests；`reference/selection.py` | complete |
| one-layer MSA forward 与 support consumer | C03 integration/parity；P1 frozen Main Oracle | complete |
| Routing-KL 与 gradient ownership | C04 detach/gradient evidence；`reference/routing_kl.py` | complete |
| FULL/SPARSE mode、switch 与 exact resume | C05 state contract；C06 real switch | complete |
| 真实语料 Router 行为与任务后果 | C06 investigation notebook + paired/token/support audits | complete within tiny-model boundary |
| 两层传播、短续训与 schedule | C07 FF/SF/FS/SS、population audit、checkpoint/resume | complete within two-layer boundary |

## Gate boundary classification

### 已证明

- support 从 Index score 经 canonical selection 进入 Main 的完整 Tensor/metadata 链可解释、可重放。
- Routing auxiliary loss 的 teacher/student 与 gradient ownership 明确；Main/backbone 不被错误更新。
- FULL→SPARSE 切换、optimizer/scheduler/scaler/RNG/data cursor 与 mode 可以可信保存恢复。
- Router KL 不完美不等于 task failure；选择质量、连续传播、NLL 与 top-1 必须分层读取。
- 单层切换可在短程吸收 execution gap；两层中未观察到下游 support 级联，同步切换是当前默认。

### 未证明但不阻塞 P2

- didx=16 是否构成唯一容量下限；完整 FP32 training/logits 反事实；更多 seed/LR。
- 四层/更深传播、width scaling、长期训练、no-warmup 公平收益、长上下文语言能力。
- Triton/CUDA correctness、性能、layout、occupancy、融合与 production backward。
- train 与 held-out 同 cadence 的 recovery curve；C07 只有高频 train、endpoint held-out 和横截面 population。

### 必须交给 P3 / 回访 R

- P3 使用 transparent Reference 作为 Oracle，先建立 GPU/profiler 测量模型，再做 tiled execution。
- 固定 support 先做 O/LSE/gradient parity，动态 Router 与 top-k margin 案例随后接入。
- P3-C06 后按实际成本触发四层/no-warmup 回访；深层实验同步记录 train/held-out probe。

## Artifact audit findings

- Phase 1 frozen Oracle 文件仍存在：support、masked dense、gathered sparse forward/backward。
- P2 semantic helpers 存在：Index BlockMax、selection、routing KL、routing diagnostics。
- C07 共同 anchor、四 mode intervention checkpoints、switch checkpoints、schedule summary、population
  summary 和 queue manifests 均可定位；population summary 记录7 checkpoints×4 batches。
- C06 token effects、cohort、odd flips、mass-Oracle、morphology、recency 与 forced-local artifacts 可定位。
- runs/checkpoints 是本地实验产物，尚不能因文档/源码已入 Git 就视为远程备份；这是交接风险而非 gate correctness blocker。

## Review framework

```text
semantic contract
-> tensor/interface ownership
-> gradient/state correctness
-> functional evidence
-> multi-layer behavior
-> artifact handoff
-> claims boundary
```

## Resources

- `docs/learning/PHASE2_CODE_TASKS.md`
- `docs/learning/P2_TRAINING_TO_P3_PLAN.md`
- `docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md`
- `docs/course_context/CURRENT_STATE.md`
- `docs/course_context/courses/phase2/C06/`
- `docs/course_context/courses/phase2/C07/`
