# Current MSA Course State

```yaml
project: MiniMax Sparse Attention reproduction and learning
repository: yza-thu-eiri/msa-lab
learning_branch: learn/phase2
hardware_target: RTX A4000 16GB / SM86
active_phase: P2
active_chapter: P2-C04
active_task: docs/learning/P2_C04_ROUTING_KL_DESIGN_TASK.md
active_planning: docs/course_context/courses/phase2/C04/
current_checkpoint: architecture-to-code design before implementation
status: p2_c04_active_code_design
prepared_next_chapter: P2-C05
p1_gate: complete_and_frozen
p2_c01: complete
p2_c02: complete
p2_c03: complete
p2_c04: active
forward_half: closed
```

本文件是**动态课程状态的唯一真源**。README、roadmap、task card、bootstrap 和历史文档不得复制当前 active/prepared 状态；需要状态时引用本文件。

## 当前位置

Phase 2 主线：

```text
P2-C01 Index score + causal BlockMax      complete
-> P2-C02 canonical Top-k selection       complete
-> P2-C03 one-layer sparse Main forward   complete
-> FORWARD HALF CLOSED
-> P2-C04 routing KL + gradient ownership ACTIVE
-> P2-C05 warmup/sparse switch + resume   next
-> P2-C06 tiny routing training
-> Gate P2
```

当前 C03 已确认的数据流：

```text
x_attn
├-> Main Q/K/V ------------------------------------┐
└-> stopgrad(x_attn) -> Index -> C01 -> C02 -> block_ids
                                                    ↓
                                         frozen Phase 1 Main
                                                    ↓
                                                O/LSE -> Wo
```

C04 只新增 routing supervision / autograd ownership；不得因为 C04 重做 C01/C02/C03 forward。

## Active task / planning

```text
active task:
  docs/learning/P2_C04_ROUTING_KL_DESIGN_TASK.md

active planning workspace:
  docs/course_context/courses/phase2/C04/
```

本章网页端理论已足够进入代码设计。第一轮本地 Codex 工作必须先做：

```text
system placement
-> module/data ownership
-> Tensor producer-consumer ledger
-> interface alternatives
```

在 learner 确认前，不直接实现完整 KL path。

`active_planning` 只在复杂多步执行需要 `planning-with-files` 时读取；它不是普通冷启动必须全文加载的控制文档。

通用教学与代码设计流程：

```text
docs/learning/COACHING_PROTOCOL.md
```

Phase 2 roadmap：

```text
docs/learning/PHASE2_CODE_TASKS.md
```

## 冻结 / reopen 边界

默认只读 correctness Oracles：

```text
src/msa_lab/contracts/support.py
src/msa_lab/reference/masked_dense.py
src/msa_lab/reference/gathered_sparse.py
src/msa_lab/reference/gathered_sparse_backward.py
```

C01/C02 semantics 已关闭；C03 forward contract 已关闭。只有出现真实消费者或 regression 证明接口不足时，才讨论最小 reopen。

```text
semantic freeze != implementation freeze
```

透明 Reference 可继续保留为 Oracle；成熟 GPU / fused / scheduled execution 属于后续阶段，不在 C04 中为性能而重构 Reference。

## 当前明确不做

C04 不实现：

- C05 warmup / sparse-switch / exact-resume state machine；
- Triton/CUDA sparse kernels；
- packed / CSR / reverse metadata scheduling；
- custom autograd production backend；
- production 性能重写。

Selected-support KL 的 unselected-block blind spot 记录即可；C05 负责启动/切换策略。

## 默认读取顺序

正常 Codex 启动只需要：

1. `AGENTS.md`
2. 本文件
3. `docs/learning/COACHING_PROTOCOL.md`
4. `active_task`
5. active task 明确要求的 source / compact handoff / API notes
6. 若当前工作需要 planning-with-files，再读取 `active_planning` 下的三文件

以下内容默认冷读、按需打开：learner profile、Phase 1 详细资料、Foundation 文档、已完成 chapter task/closure、PyTorch notes、acceptance assertions。

## 状态更新规则

只有在 learner 明确激活/关闭 chapter、课程合同发生变化，或冻结工作被明确 reopen 后，才更新本文件。切换 chapter 时，同时更新 `active_task` 与 `active_planning`；不要复用上一章 planning workspace。
