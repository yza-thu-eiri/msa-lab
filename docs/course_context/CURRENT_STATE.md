# Current MSA Course State

```yaml
project: MiniMax Sparse Attention reproduction and learning
repository: yza-thu-eiri/msa-lab
learning_branch: learn/phase2
hardware_target: RTX A4000 16GB / SM86
active_phase: P2
active_chapter: none
active_task: none
active_planning: none
current_checkpoint: P2-C05 complete and frozen; P2-C06 prepared but not activated
status: p2_c05_complete_c06_prepared
prepared_next_chapter: P2-C06
p1_gate: complete_and_frozen
p2_c01: complete
p2_c02: complete
p2_c03: complete
p2_c04: complete
p2_c05: complete
forward_half: closed
flashattention_algorithm_bridge: complete_initial
```

本文件是**动态课程状态的唯一真源**。README、roadmap、task card、bootstrap 和历史文档不得复制当前 active/prepared 状态；需要状态时引用本文件。

## 当前位置

Phase 2 主线：

```text
P2-C01 Index score + causal BlockMax      complete
-> P2-C02 canonical Top-k selection       complete
-> P2-C03 one-layer sparse Main forward   complete
-> FORWARD HALF CLOSED
-> P2-C04 routing KL + gradient ownership complete
-> P2-C05 warmup/sparse switch + resume   complete
-> P2-C06 tiny routing training           prepared, not active
-> Gate P2
```

## FlashAttention algorithm bridge

Phase 2 主线之外已完成一轮 FlashAttention 算法预备学习，当前定位为：

```text
algorithm understanding: initial bridge complete
implementation / kernel evidence: not started
course progression impact: none
```

稳定记录：

```text
docs/learning/FLASHATTENTION_ALGORITHM_BRIDGE.md
```

该 bridge 不激活或关闭任何 Phase 2 chapter，也不授权提前重写 transparent Reference。后续到 Phase 3 时，默认直接从 online-softmax / tile lifetime 的 Triton 与 GPU 映射继续；只有实现暴露真实概念缺口时才局部回看算法。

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

C05 已完成并冻结：训练侧由 `global_step + warmup_steps` 唯一决定 FULL/SPARSE mode；同一
`CausalMSAAttention` 与同一套 Main 参数在 projection 后切换 execution path；FULL 使用 dense
causal Main 与完整 causal-support KL；checkpoint 恢复从持久事实重建 mode，并已证明跨
FULL/切换点/SPARSE 的 one-layer exact trajectory。当前暂停在 C06 激活之前。

## Completed C05 package

```text
frozen task contract:
  docs/learning/P2_C05_WARMUP_SWITCH_RESUME_TASK.md

frozen planning workspace:
  docs/course_context/courses/phase2/C05/
```

Implementation / evidence：

```text
src/msa_lab/training/mode.py
src/msa_lab/config.py
src/msa_lab/model/msa_attention.py
tests/test_warmup_mode.py
tests/test_msa_warmup_integration.py
tests/test_msa_exact_resume.py
```

Observed closure evidence：

```text
C05 exact-resume split cases: 3 passed
C05-C + C05-D:                9 passed
full repository suite:        40 passed
RNG/data-cursor faults:       detected
```

这些证据证明 one-layer mode boundary、同参数 FULL/SPARSE execution、full-support supervision
和 safe-point exact resume；不证明真实 router 已学会、完整 MSA model/config promotion、
checkpoint crash atomicity 或 production kernel 性能。

## Completed C04 package

```text
frozen task contract:
  docs/learning/P2_C04_ROUTING_KL_DESIGN_TASK.md

frozen planning workspace:
  docs/course_context/courses/phase2/C04/
```

Learner-owned / jointly completed implementation：

```text
src/msa_lab/reference/routing_kl.py
src/msa_lab/model/msa_attention.py
```

Observed evidence：

```text
standalone + integration focused suite: 9 passed
full repository suite: 23 passed
teacher detach / Index-input detach controlled faults: passed
lambda-zero control: passed
dynamic selection / fixed replay parity: passed
```

这些证据证明透明 Reference 的 routing-KL 数学、one-layer integration 与 gradient
ownership；不证明 production kernel 性能，也不覆盖 C05 warmup/switch/resume state。

`active_planning` 只在复杂多步执行需要 `planning-with-files` 时读取；它不是普通冷启动必须全文加载的控制文档。

通用教学与代码设计流程：

```text
docs/learning/COACHING_PROTOCOL.md
```

Phase 2 roadmap：

```text
docs/learning/PHASE2_CODE_TASKS.md
```

FlashAttention 算法桥接：

```text
docs/learning/FLASHATTENTION_ALGORITHM_BRIDGE.md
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

## 当前暂停 / C06 激活边界

C05 已冻结。learner 明确激活并共同建立 C06 task/planning 前，不开始：

- tiny remote-dependency task 与 routing learning experiment；
- diagnostic metric spine 与 controlled comparison；
- multi-layer MSA promotion；
- Triton/CUDA sparse kernels；
- packed / CSR / reverse metadata scheduling；
- custom autograd production backend；
- production 性能重写。

已完成的 FlashAttention 算法 bridge 只作为后续 mature execution 的预备知识，不改变上述
C06 激活边界。

Selected-support KL 的 unselected-block blind spot 继续作为 C06 实验解释边界，不在暂停期
提前堆 diagnostics。

C06 激活后按 roadmap 的粗顺序设计：

```text
oracle/task sanity
-> tiny overfit
-> one-layer routing training
-> problem-driven diagnostics / fault / comparison
-> multi-layer promotion
```

## 默认读取顺序

正常 Codex 启动只需要：

1. `AGENTS.md`
2. 本文件
3. `docs/learning/COACHING_PROTOCOL.md`
4. 若 `active_task` 非空，再读取 active task
5. active task 明确要求的 source / compact handoff / API notes
6. 若 `active_planning` 非空且当前工作需要 planning-with-files，再读取其三文件

以下内容默认冷读、按需打开：learner profile、Phase 1 详细资料、Foundation 文档、已完成 chapter task/closure、PyTorch notes、acceptance assertions。

## 状态更新规则

只有在 learner 明确激活/关闭 chapter、课程合同发生变化，或冻结工作被明确 reopen 后，才更新本文件。切换 chapter 时，同时更新 `active_task` 与 `active_planning`；不要复用上一章 planning workspace。
