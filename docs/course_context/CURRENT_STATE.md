# Current MSA Course State

```yaml
project: MiniMax Sparse Attention reproduction and learning
repository: yza-thu-eiri/msa-lab
branch: learn/phase2
hardware_target: RTX A4000 16GB / SM86
active_phase: P2
active_chapter: P2-C04
prepared_next_chapter: P2-C05
current_checkpoint: P2-C04 active; webpage theory closed enough for local architecture-to-code design
status: p2_c04_active_code_design
p1_gate: complete_and_frozen
p2_c01: complete
p2_c02: complete
p2_c03: complete
p2_c04: active
branch_model: one_cumulative_branch_per_phase
learning_mode: architecture_to_code_design_rehearsal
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
-> P2-C04 routing KL + gradient ownership        [ACTIVE]
-> P2-C05 warmup/sparse switch + exact resume   [PREPARED NEXT]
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

Semantic freeze does not mean permanent implementation freeze. Transparent Python-loop References may remain as correctness Oracles while later performance phases build separate mature execution paths and prove parity.

## Course-design baseline

Long-term learner/course preferences:

```text
docs/course_context/LEARNER_CURRICULUM_PROFILE.md
```

General learner-first coaching:

```text
docs/learning/COACHING_PROTOCOL.md
```

Reusable coarse-to-fine code-design process:

```text
docs/learning/CODE_DESIGN_REHEARSAL_PROTOCOL.md
```

Phase 2 implementation/API notes:

```text
docs/learning/PYTORCH_PHASE2_NOTES.md
```

Core coaching rules:

```text
learner-first != blank-page-first
system goal -> architecture -> data flow -> interface -> algorithm -> local code -> integration -> evidence
```

For non-trivial learner-owned code, architecture/data-flow/interface design comes before a complete implementation. The learner must participate materially in the high-level decomposition.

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

该 Reference 作为后续章节的评分语义边界；不要因为 C04 需要 token-level Index score 就重写 BlockMax/selection 语义。若需要暴露或重算 token score，应在 C04 设计阶段先明确消费者和接口。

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

C03 forward half remains closed. C04 may add the minimum training-state/auxiliary path justified by an explicit consumer, but must not casually redesign the C03 forward contract.

## Immediate objective — P2-C04 active

Webpage theory for the C04 core has been worked through and should be treated as design input rather than re-taught locally.

Active task:

```text
docs/learning/P2_C04_ROUTING_KL_DESIGN_TASK.md
```

Reusable local design protocol:

```text
docs/learning/CODE_DESIGN_REHEARSAL_PROTOCOL.md
```

C04 code work must proceed coarse-to-fine:

```text
system placement
-> module architecture
-> Tensor/state producer-consumer ledger
-> interface alternatives and ownership
-> semantic algorithm decomposition
-> learner-owned local implementation
-> minimal integration
-> gradient/evidence probes
```

The first local Codex turn must not implement the full KL path. It must inspect current C03/C01/support/Main surfaces, show where the needed data currently lives, compare plausible interface boundaries, and stop for learner confirmation.

### C04 theory contract already established

```text
same effective selected-token support

Main:
per-Q-head selected-token logits
-> softmax per head over all selected tokens
-> reshape Hq = Hkv * G
-> mean probabilities over G
-> P_teacher
-> detach

Index:
token-level Index score on the same support
-> softmax per Hkv router
-> P_idx

routing loss:
D_KL(P_teacher || P_idx)
-> local logit gradient = P_idx - P_teacher
-> one KL per (batch, query, Hkv)
-> mean over valid rows
```

Do not use BlockMax/Midx as the KL student distribution. Do not average Main logits across GQA heads before softmax.

Gradient ownership:

```text
teacher detach:
  routing KL must not update Main

x_attn -> Index detach:
  routing KL must not update the shared backbone

q_idx_proj / k_idx_proj:
  must remain differentiable and receive routing-KL gradients
```

`lambda_kl` is a training hyperparameter; adaptive lambda research is out of scope.

Selected-support KL has a known blind spot for important unselected blocks. Record it; do not solve it in C04. C05 owns warmup/sparse-switch/resume. C04 should only leave a reusable full-support loss form/interface so C05 does not invent a second loss definition.

### C04 evidence target

Required mechanism-level evidence includes:

```text
hand-computable teacher/student/KL fixture
GQA probability-average fixture
same-support / mask correctness
forward-KL direction and reduction sanity
gradient ownership probe
teacher-detach fault
Index-input-detach fault
lambda_kl = 0 control
upstream regression
```

Do not infer gradient ownership from source inspection alone.

## Phase 2 teaching contract

Use together:

```text
docs/course_context/LEARNER_CURRICULUM_PROFILE.md
docs/learning/COACHING_PROTOCOL.md
docs/learning/CODE_DESIGN_REHEARSAL_PROTOCOL.md
docs/course_context/PATCH_GATE_P1_TO_P2-C01.md
docs/learning/PHASE2_CODE_TASKS.md
docs/learning/P2_C04_ROUTING_KL_DESIGN_TASK.md
```

Key Phase 2 learning constraints:

- keep the whole module visible before local code work;
- move from coarse-grained task to architecture, flow, interface, then fine-grained code;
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

```text
FORWARD HALF CLOSED
X -> Index -> Selection -> Main -> O/LSE
```

### C04 — active

```text
webpage theory complete enough to code-design
-> architecture-to-code rehearsal
-> teacher/student Reference/interface
-> KL + reduction/lambda integration
-> selected/full support forms
-> detach/ownership
-> gradient probes
-> C04 gate
```

### C05 — prepared next, inactive

Treat checkpoint/resume as a new engineering domain only after C04 closes:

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

## Default read order — P2-C04 active

1. `AGENTS.md`
2. `docs/course_context/CURRENT_STATE.md`
3. `docs/course_context/CONTEXT_ROUTING.md`
4. `docs/course_context/LEARNER_CURRICULUM_PROFILE.md`
5. `docs/learning/COACHING_PROTOCOL.md`
6. `docs/learning/CODE_DESIGN_REHEARSAL_PROTOCOL.md`
7. `docs/learning/P2_C04_ROUTING_KL_DESIGN_TASK.md`
8. `docs/learning/P2_C03_CLOSURE_AND_C04_BRIDGE.md` section 11 / C04 bridge as needed
9. relevant C03/C01/support/Main source files identified by the task
10. `docs/learning/PYTORCH_PHASE2_NOTES.md` only when API/implementation context requires it

Do not preload C05 implementation details or detailed acceptance assertions. Open frozen Phase 1 implementation only where C04 needs it as Oracle/compatibility evidence.

## State update rule

Update this file only after explicit chapter activation/completion, course-contract change, or reopening frozen work.
