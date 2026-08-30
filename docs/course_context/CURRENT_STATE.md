# Current MSA Course State

```yaml
project: MiniMax Sparse Attention reproduction and learning
repository: yza-thu-eiri/msa-lab
branch: learn/phase2
hardware_target: RTX A4000 16GB / SM86
active_phase: P2
active_chapter: none
prepared_next_chapter: P2-C01
current_checkpoint: Phase 2 course contract declared from frozen Phase 1
status: phase2_ready_for_c01_activation
p1_gate: complete_and_frozen
p2_c01: prepared_not_active
branch_model: one_cumulative_branch_per_phase
learning_mode: top_down_design_then_learner_first_implementation
```

## Branch model

```text
main
-> stable dense GQA baseline and promoted milestones

learn/phase1
-> frozen cumulative Phase 1 learning line
-> C01-C04 correctness References + C05 GPU evidence

learn/phase2
-> cumulative Phase 2 learning line
-> learned-routing and training-semantics course
```

Chapter progress is declared in this file. Completed milestones are recorded by immutable commits, not by creating chapter-named branches.

## Transition contract

Phase 2 was declared from the frozen Phase 1 HEAD through:

```text
docs/course_context/PATCH_GATE_P1_TO_P2-C01.md
docs/learning/PHASE2_CODE_TASKS.md
```

The six core chapters are:

```text
P2-C01 Index Branch + causal BlockMax
-> P2-C02 Top-k + current-local + canonical selection
-> P2-C03 one-layer complete MSA forward + complexity
-> P2-C04 selected-support KL + gradient ownership
-> P2-C05 warmup/sparse switch + exact resume
-> P2-C06 tiny routing training + diagnostics + multi-layer promotion
-> GATE-P2
```

`P2-C07` dense-to-MSA continued pretraining remains optional and is not a Gate P2 blocker.

## Frozen Phase 1 inputs

The following remain read-only correctness References unless the learner explicitly reopens Phase 1 for a retrospective correction:

```text
src/msa_lab/contracts/support.py
src/msa_lab/reference/masked_dense.py
src/msa_lab/reference/gathered_sparse.py
src/msa_lab/reference/gathered_sparse_backward.py
```

Phase 1 performance evidence remains:

```text
benchmarks/reference/benchmark_forward.py
evidence/p1_c05_gpu_facts.md
```

P1-C05 established that transparent gathered execution can reduce main attention FLOPs while remaining dominated by host-driven control flow, dynamic shapes, synchronization, indexing, and tiny kernels. Phase 2 therefore does not refactor the frozen References for speed and does not use their timing as production sparse-kernel evidence.

## Immediate objective

No Phase 2 chapter is active yet. `P2-C01` is prepared as the next learning block.

When the learner explicitly starts P2-C01:

1. begin on the webpage with the complete Index/BlockMax problem and data flow;
2. establish shapes, causal/block semantics, retained outputs, and evidence boundary;
3. then begin the first local transparent PyTorch Index/BlockMax Reference checkpoint;
4. let the learner make the first meaningful implementation attempt before Codex reveals a full solution.

Do not begin P2-C02 or later work automatically after C01 planning.

## Phase 2 teaching contract

Use `docs/learning/COACHING_PROTOCOL.md` plus the Phase 2 transition contract.

In particular:

- show the whole module before helper-function syntax;
- checkpoints are cohesive modules/experiments, not tiny API steps;
- reuse fluent Phase 1 concepts with short recall only;
- keep `selection -> support -> execution` visible;
- label new tensor semantic axes on first appearance;
- show gradient source/owner/detach/destination before local backward formulas;
- give unfamiliar PyTorch syntax only when first reused or when actually blocking;
- state what each experiment can and cannot prove;
- reconnect local work to the full MSA route before advancing.

## Current execution boundary

Phase 2 is a transparent PyTorch learned-routing/training-semantics phase.

Do not begin unless a later phase explicitly unlocks them:

- Triton/CUDA sparse attention kernels;
- packed/CSR schedulers and reverse metadata;
- custom autograd backend integration;
- online-softmax production tiling;
- multi-CTA/hierarchical partial combine;
- performance-driven rewrites of Phase 1 References.

No new Python environment is required; repository commands continue through `.venv/bin/python` on the existing A4000 environment.

## Read by default on `learn/phase2`

1. `AGENTS.md`
2. `docs/course_context/CURRENT_STATE.md`
3. `docs/course_context/CONTEXT_ROUTING.md`
4. `docs/learning/COACHING_PROTOCOL.md`
5. `docs/course_context/PATCH_GATE_P1_TO_P2-C01.md`
6. `docs/learning/PHASE2_CODE_TASKS.md`
7. the active chapter-specific task/source only after activation

Open Phase 1 source/tests only when the active Phase 2 checkpoint needs them as an Oracle or compatibility contract.

## State update rule

Update this file only after the learner explicitly activates/completes a chapter, changes the branch/course contract, or reopens frozen Phase 1 work. A prepared chapter is not an active chapter.
