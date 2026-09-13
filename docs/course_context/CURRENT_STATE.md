# Current MSA Course State

```yaml
project: MiniMax Sparse Attention reproduction and learning
repository: yza-thu-eiri/msa-lab
branch: learn/phase2
hardware_target: RTX A4000 16GB / SM86
active_phase: P2
active_chapter: none
prepared_next_chapter: P2-C04
current_checkpoint: FORWARD HALF CLOSED; P2-C04 prepared but not activated
status: p2_forward_half_closed
p1_gate: complete_and_frozen
p2_c01: complete
p2_c02: complete
p2_c03: complete
branch_model: one_cumulative_branch_per_phase
learning_mode: input_output_first_with_collaborative_decomposition
```

## Branch model

```text
main
-> stable dense GQA baseline and promoted milestones

learn/phase1
-> frozen cumulative Phase 1 line
-> C01-C04 correctness References + C05 GPU evidence

learn/phase2
-> cumulative Phase 2 learned-routing/training-semantics line
```

Chapter progress is declared here. Completed milestones are recorded by commits, not chapter branches.

## Phase 2 V2.1 route

```text
P2-C01 Index Branch + causal BlockMax
-> P2-C02 Top-k + current-local + canonical selection
-> P2-C03 one-layer complete MSA forward + complexity
-> FORWARD HALF CLOSED
-> P2-C04 routing KL + gradient ownership
-> P2-C05 warmup/sparse switch + exact resume
-> P2-C06 tiny routing training + diagnostics + multi-layer promotion
-> GATE-P2

post-Gate optional:
P2-C07 Dense -> MSA transfer / CPT
```

C07 is a transfer/application extension and is not a Gate blocker.

## Frozen Phase 1 inputs

Read-only correctness References unless explicitly reopened:

```text
src/msa_lab/contracts/support.py
src/msa_lab/reference/masked_dense.py
src/msa_lab/reference/gathered_sparse.py
src/msa_lab/reference/gathered_sparse_backward.py
```

Frozen performance evidence:

```text
benchmarks/reference/benchmark_forward.py
evidence/p1_c05_gpu_facts.md
```

Compact Phase 1 handoff:

```text
docs/course_context/PHASE1_SUMMARY.md
```

Phase 2 must not refactor the frozen References for speed or use their timing as production sparse-kernel evidence.

## Course-design baseline

Long-term learner/course preferences:

```text
docs/course_context/LEARNER_CURRICULUM_PROFILE.md
```

Phase 2 implementation/API notes:

```text
docs/learning/PYTORCH_PHASE2_NOTES.md
```

Core coaching rule:

```text
learner-first != blank-page-first
```

Before insisting on independent implementation, distinguish concept, math-to-tensor mapping, PyTorch/API, codebase-integration, and new-domain blockers. Use the minimum useful bridge while keeping the learner responsible for the central reasoning.

## P2-C01 完成包

P2-C01 的精确 token score、causal mask 与 BlockMax 已由 learner 完成并通过 gate。

任务与只读 evidence：

```text
docs/learning/P2_C01_INDEX_BLOCKMAX_TASK.md
learning_tasks/phase2/test_p2_c01_index_blockmax.py
learning_debug/phase2/test_p2_c01_debug_cases.py
```

Learner-owned Reference：

```text
src/msa_lab/reference/index_blockmax.py
```

实际验证结果：

```text
focused debug: 3/3 passed
P2-C01 acceptance: 16/16 passed
compileall src: passed
stable regression: 14/14 passed
```

该 Reference 现在作为 P2-C02 的只读评分输入边界；不要为了 selection 重构它。

## P2-C02 完成包

P2-C02 的输入/输出、不变量与共同推导出的 selection 数据流记录在：

```text
docs/learning/P2_C02_SELECTION_DESIGN_TASK.md
```

Learner-owned Reference：

```text
src/msa_lab/reference/selection.py
```

当前 public contract：

```text
Midx [B,N,Hkv,Nb]
+ block_size
+ k
-> block_ids   [B,N,Hkv,k]
-> valid_count [B,N,Hkv]
```

共同确认的主数据流：

```text
Midx
-> current-local ranking score = +inf
-> stable relevance sort
-> take first k values / block indices
-> selected value == -inf means invalid slot
-> valid_count
-> invalid block ID -> Nb sentinel
-> block-ID ascending canonical sort
-> Nb sentinel -> -1 padding
```

Tie contract：relevance score 相同时，较小 block ID 优先。

实际验证结果：

```text
focused debug: 3/3 passed
P2-C02 acceptance: 19/19 passed
P2-C01 debug regression: 3/3 passed
P2-C01 acceptance regression: 16/16 passed
compileall src: passed
stable regression: 14/14 passed
frozen source/evidence audit: passed
```

## Immediate objective

P2-C02 已完成并冻结为后续章节的 selection contract。Foundation dense 学习插曲也已
完成：learner 已亲手写出 dense GQA、attention、TransformerBlock 与 TinyCausalLM
candidate，并完成 seed/candidate 源码对照。candidate 保留为透明学习实现，当前 dense
seed 继续作为 active baseline；本次学习不要求立刻 promotion 或替换 runtime。

Foundation Interlude 的任务卡与长期代码所有权合同：

```text
docs/learning/FOUNDATION_INTERLUDE_DENSE_REBUILD_TASK.md
docs/course_context/CODE_OWNERSHIP_AND_REPLACEMENT_PLAN.md
```

它不是新的 P2 chapter，也不改变 C01/C02 或 frozen Phase 1 的合同。learner 已完成
`CausalMSAAttention` 的 constructor、fixed/real routing、frozen Main、O/LSE、`o_proj`
与 aux 边界，并通过 C03 hand evidence 与上游回归。FORWARD HALF 已关闭；P2-C04 仅为
prepared next chapter，尚未激活，training 与 kernel 工作继续保持 cold。

## P2-C03 完成包

完整学习复盘、成熟代码结构、production mapping 与 C04 bridge：

```text
docs/learning/P2_C03_CLOSURE_AND_C04_BRIDGE.md
```

Learner-owned one-layer implementation：

```text
src/msa_lab/model/msa_attention.py
```

Codex-assisted debug evidence：

```text
learning_debug/phase2/test_p2_c03_debug_cases.py
```

已确认的数据流：

```text
x_attn
├-> Main Q/K/V ------------------------------------┐
└-> stopgrad -> Qidx/Kidx -> C01 -> C02 -> block_ids
                                                    ↓
                                         frozen Phase 1 Main
                                                    ↓
                                                O/LSE -> Wo
```

实际验证结果：

```text
C03 hand cases: 2/2 passed
P2-C01/C02 regression: 41/41 passed
Phase 1 frozen regression: 63/63 passed
stable baseline: 14/14 passed
compileall: passed
frozen source/diff audit: passed
```

All-visible sparse 与 dense 的观察误差：output max abs `4.47e-8`，LSE max abs
`2.38e-7`。复杂度账本保持算法口径：

```text
Index ~ Hkv * didx * N^2
Main  ~ 4 * Hq * D * N * k * Bk
```

## Phase 2 teaching contract

Use together:

```text
docs/course_context/LEARNER_CURRICULUM_PROFILE.md
docs/learning/COACHING_PROTOCOL.md
docs/course_context/PATCH_GATE_P1_TO_P2-C01.md
docs/learning/PHASE2_CODE_TASKS.md
```

Key Phase 2 learning constraints:

- keep the whole module visible before local code work;
- explain what stays, what changes, and why the current chapter exists;
- reuse fluent Phase 1 concepts rather than re-teaching them;
- keep `selection -> support -> execution` visible when routing changes;
- support mathematics-to-tensor-to-code correspondence incrementally;
- teach missing APIs directly when semantics are already understood;
- use a short ramp for genuinely new engineering/tool domains;
- allow learner-written semantic comments as a learning/recovery artifact;
- use problem-driven metrics/tools rather than front-loading catalogs;
- state what evidence can and cannot prove.

## Phase 2 structural checkpoints

### After C03

Explicitly mark:

```text
FORWARD HALF CLOSED
X -> Index -> Selection -> Main -> O/LSE
```

The next half asks how the router learns and when it controls Main.

### C04

Progress internally:

```text
why routing supervision
-> teacher/student
-> KL + reduction/lambda
-> full-support transfer
-> detach/ownership
-> gradient probes
```

### C05

Treat checkpoint/resume as a new engineering domain:

```text
warmup intuition
-> minimal state machine
-> inspect existing resume infrastructure
-> add Phase 2 state
-> exact resume evidence
```

### C06

Use progressive diagnostics:

```text
task/oracle
-> tiny overfit
-> short single-layer training
-> minimal metric spine
-> deeper diagnostics only as needed
-> one fault
-> one controlled comparison
-> multi-layer promotion
```

## Gate P2 additions

Besides the core routing/training evidence, Gate P2 should include:

- explicit KL reduction/lambda/support-mode contract;
- compact experiment manifest with config/seed/mode/checkpoint/key metrics;
- lightweight paper/official-public-code shadow for BlockMax -> Top-k -> sparse/canonical IDs;
- no production-kernel performance claim.

Optional real-text sanity and C07 transfer/CPT occur only after the core Gate when useful.

## Current execution boundary

Phase 2 remains transparent PyTorch learned-routing/training semantics.

Do not begin unless a later phase explicitly unlocks:

- Triton/CUDA sparse attention kernels;
- packed/CSR schedulers/reverse metadata;
- custom autograd backend replacement;
- online-softmax production tiling;
- multi-CTA/hierarchical combine;
- large-N/low-precision production benchmarking;
- performance-driven rewrites of Phase 1 References.

No new Python environment is required; repository Python continues through `.venv/bin/python` on the existing A4000 environment.

## Default read order

1. `AGENTS.md`
2. `docs/course_context/CURRENT_STATE.md`
3. `docs/course_context/CONTEXT_ROUTING.md`
4. `docs/course_context/CODE_OWNERSHIP_AND_REPLACEMENT_PLAN.md` while Foundation
   Interlude is active
5. `docs/learning/FOUNDATION_INTERLUDE_DENSE_REBUILD_TASK.md` while Foundation
   Interlude is active
6. `docs/course_context/LEARNER_CURRICULUM_PROFILE.md`
7. `docs/learning/COACHING_PROTOCOL.md`
8. `docs/course_context/PATCH_GATE_P1_TO_P2-C01.md`
9. Phase overview + active section in `docs/learning/PHASE2_CODE_TASKS.md`
10. `docs/learning/PYTORCH_PHASE2_NOTES.md` when API/implementation context is active
11. `docs/learning/P2_C02_SELECTION_DESIGN_TASK.md`
12. `src/msa_lab/reference/selection.py`

Do not preload inactive chapter detail or detailed acceptance assertions. Open Phase 1 implementation/tests only when the active Phase 2 checkpoint needs them as Oracle/compatibility evidence.

## State update rule

Update this file only after explicit chapter activation/completion, course-contract change, or reopening frozen Phase 1 work. A prepared chapter is not active.
