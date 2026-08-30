# Current MSA Course State

```yaml
project: MiniMax Sparse Attention reproduction and learning
repository: yza-thu-eiri/msa-lab
branch: learn/phase1
hardware_target: RTX A4000 16GB / SM86
active_phase: P1
active_chapter: none
prepared_next_chapter: none
current_checkpoint: P1-C05 frozen GPU facts and evidence
status: phase1_complete_frozen_ready_for_phase2_design
c01_gate: confirmed_and_frozen
c02_gate: confirmed_and_frozen
c03_gate: confirmed_and_frozen
c04_gate: confirmed_and_frozen
c05_gate: confirmed_and_frozen
c04_web_theory: complete
branch_model: one_cumulative_branch_per_phase
learning_mode: learner_first_attempt_then_incremental_review
```

## Branch model

`learn/phase1` is the only active Phase 1 development line. Chapter changes do
not create new branches. This file records the active chapter and checkpoint;
immutable commits record completed milestones.

Legacy chapter-named branches are historical only and must not receive new work.

## Frozen correctness baseline

P1-C01 through P1-C04 are complete and frozen as the transparent correctness
baseline:

- P1-C01 defines valid raw selected-block metadata and exact effective causal token support;
- P1-C02 provides the masked-dense GQA semantic Oracle;
- P1-C03 provides the selected-only gathered sparse forward Reference;
- P1-C04 provides the fixed-selection gathered sparse GQA manual backward,
  including output, softmax, optional LSE, scaled-score, and scatter-add paths.

These files remain intentionally simple mathematical/debugging References. Do
not refactor them merely to remove Python loops, shorten the code, vectorize the
execution, or introduce production mechanisms. Later chapters should compare
against them rather than silently replace their role.

A retrospective edit to C01-C04 requires explicit learner authorization and
fresh regression evidence.

## Confirmed P1-C04 evidence

Fresh learner-local evidence previously confirmed:

- 2 focused debugger cases;
- 7 C04 acceptance cases;
- 43 C01-C03 upstream acceptance cases;
- full-source compileall;
- 14 dense baseline tests.

The learner's local checkout and fresh command output remain authoritative.
Repository state commits do not substitute for local execution evidence.

## P1-C04 frozen implementation

```text
src/msa_lab/reference/gathered_sparse_backward.py
```

The implementation is a transparent Python-loop manual backward for fixed
selection. Selection metadata remains non-differentiable, and the implementation
does not call autograd internally.

Supporting frozen learning surfaces:

```text
docs/learning/P1_C04_NUMERICS_GRADIENTS_TASK.md
docs/learning/PYTORCH_PHASE1_NOTES.md
learning_debug/phase1/test_p1_c04_debug_cases.py
learning_tasks/phase1/test_p1_c04_numerics_gradients.py
learning_transfer/phase1/test_p1_c04_low_precision_transfer.py
```

## Completed P1-C04 checkpoints

1. C04-A — complete: contract, grouped layouts, support, selected forward replay;
2. C04-B — complete: output aggregation backward;
3. C04-C — complete: softmax plus optional LSE backward;
4. C04-D — complete: scaled score backward;
5. C04-E — complete: original-token scatter-add and gradient return;
6. C04-F — core evidence complete: float64/autograd, float32 semantics, boundary,
   upstream regression, compileall, and dense baseline.

Optional low-precision transfer remains deferred and is not part of the frozen
C04 core gate.

## Frozen P1-C05 evidence

P1-C05 completed the first evidence-backed comparison of the three frozen
forward callables. Its learner-owned harness and concise evidence record are:

```text
benchmarks/reference/benchmark_forward.py
evidence/p1_c05_gpu_facts.md
```

The gate established smoke correctness, CUDA Event timing, controlled Ksel
support/latency scans, theoretical main-FLOPs accounting, and PyTorch
Profiler/Perfetto cost attribution. The evidence describes the current
transparent References and does not claim production sparse-kernel speedup.

## Immediate objective

Phase 1 is complete and frozen. No chapter or Phase 2 implementation is active
at this exact state. The next action is to design and explicitly activate a
Phase 2 contract before implementing a higher-maturity execution strategy.

Until then:

- treat C01-C04 as read-only correctness References;
- treat the C05 harness and evidence as the frozen Phase 1 performance baseline;
- use `docs/learning/PYTORCH_PHASE1_NOTES.md` for retrospective API review;
- do not begin a vectorized surrogate, scheduler, or production kernel.

## Read by default after the Phase 1 freeze

1. `AGENTS.md`
2. `docs/course_context/CURRENT_STATE.md`
3. `docs/course_context/CONTEXT_ROUTING.md`
4. `docs/learning/PHASE1_CODE_TASKS.md`
5. `docs/course_context/P1_C05_FREEZE.md`

Open C01-C04 source/task files only for retrospective review or when the next
chapter explicitly requires them as baseline evidence.

## Current exclusions

Until Phase 2 is explicitly designed and activated, do not implement gradients
with respect to selection metadata, custom
`torch.autograd.Function`, padded/vectorized surrogates, packed/CSR scheduling,
reverse metadata, Triton/CUDA kernels, online-softmax kernels, multi-CTA partial
combine, hierarchical combine, optimizer integration, or end-to-end sparse
training.

The C01 contract rejects duplicate raw block IDs and C03 canonicalizes effective
support. P1-C04 does not create a duplicate-slot execution contract.

## State update rule

Update this file again only when the learner explicitly activates a Phase 2
contract or explicitly reopens a frozen Phase 1 baseline for retrospective
correction. Do not infer Phase 2 branch policy from the completed Phase 1 line.
