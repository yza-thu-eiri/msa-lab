# Current MSA Course State

```yaml
project: MiniMax Sparse Attention reproduction and learning
repository: yza-thu-eiri/msa-lab
branch: learn/phase2
hardware_target: RTX A4000 16GB / SM86
active_phase: P2
active_chapter: none
prepared_next_chapter: P2-C01
current_checkpoint: Phase 2 V2.1 curriculum and P2-C01 execution package prepared
status: phase2_v2_1_ready_for_c01_activation
p1_gate: complete_and_frozen
p2_c01: prepared_not_active
branch_model: one_cumulative_branch_per_phase
learning_mode: top_down_design_with_adaptive_implementation_support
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

## P2-C01 prepared execution package

The first chapter now has its local exercise package prepared, but **no learner-owned Phase 2 source has been created or implemented yet**.

Prepared task/evidence:

```text
docs/learning/P2_C01_INDEX_BLOCKMAX_TASK.md
learning_tasks/phase2/test_p2_c01_index_blockmax.py
learning_debug/phase2/test_p2_c01_debug_cases.py
```

Planned learner-owned source after explicit activation and webpage design agreement:

```text
src/msa_lab/reference/index_blockmax.py
```

The prepared acceptance/debug files import that future source and therefore are not meant to run before the C01 scaffold exists. Stable root `pytest` remains unaffected because repository `testpaths` points to `tests/`.

## Immediate objective

No Phase 2 chapter is active. `P2-C01` is prepared as the next learning block.

When the learner explicitly starts C01:

1. begin on the webpage with why Index exists and what changes relative to Phase 1;
2. establish the C01 slice of the complete MSA flow;
3. finalize one small Phase-wide teaching fixture for C01-C04 where practical;
4. establish Index shapes, causal token-score/BlockMax semantics, output/consumer, and evidence boundary;
5. read the C01 task card and check implementation readiness: concept vs tensor decomposition vs API blocker;
6. only then create the minimal learner scaffold for `src/msa_lab/reference/index_blockmax.py` and begin the transparent Reference checkpoint;
7. use the prepared debugger first, then the acceptance contract.

Do not activate or implement P2-C02 automatically.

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
4. `docs/course_context/LEARNER_CURRICULUM_PROFILE.md`
5. `docs/learning/COACHING_PROTOCOL.md`
6. `docs/course_context/PATCH_GATE_P1_TO_P2-C01.md`
7. Phase overview + prepared/active chapter section in `docs/learning/PHASE2_CODE_TASKS.md`
8. `docs/learning/PYTORCH_PHASE2_NOTES.md` when API/implementation context is active
9. `docs/learning/P2_C01_INDEX_BLOCKMAX_TASK.md` only when C01 has been explicitly started / activated
10. active learner source plus narrow debugger/acceptance evidence only after activation

Do not preload inactive chapter detail or detailed acceptance assertions. Open Phase 1 implementation/tests only when the active Phase 2 checkpoint needs them as Oracle/compatibility evidence.

## State update rule

Update this file only after explicit chapter activation/completion, course-contract change, or reopening frozen Phase 1 work. A prepared chapter is not active.
