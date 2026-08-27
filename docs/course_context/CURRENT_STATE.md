# Current MSA Course State

```yaml
project: MiniMax Sparse Attention reproduction and learning
repository: yza-thu-eiri/msa-lab
branch: learn/phase1
hardware_target: RTX A4000 16GB / SM86
active_phase: P1
active_chapter: P1-C04
prepared_next_chapter: P1-C05
current_checkpoint: P1-C04 core gate confirmed by fresh local validation
status: ready_for_webpage_handoff
c01_gate: confirmed_by_learner_local_validation
c02_gate: confirmed_by_fresh_local_validation
c03_gate: confirmed_by_fresh_local_validation
c04_gate: confirmed_by_fresh_local_validation
c04_web_theory: complete
branch_model: one_cumulative_branch_per_phase
learning_mode: learner_first_attempt_then_incremental_review
```

## Branch model

`learn/phase1` is the only active Phase 1 development line. Chapter changes do
not create new branches. This file records the active chapter and checkpoint;
immutable commits or tags record completed milestones.

Legacy chapter-named branches are historical only and must not receive new work.

## Confirmed upstream snapshot

- P1-C01 defines valid raw selected-block metadata and exact effective causal
  token support;
- P1-C02 provides the masked-dense GQA semantic Oracle;
- P1-C03 provides the selected-only gathered sparse forward Reference;
- P1-C04 provides the fixed-selection gathered sparse GQA manual backward,
  including output, softmax, optional LSE, scaled-score, and scatter-add paths;
- the learner completed the P1-C04 webpage theory handoff covering grouped GQA
  gradients, softmax/LSE backward, gather scatter-add, and the three-layer
  validation strategy;
- fresh local evidence confirmed 2 focused debugger cases, 7 C04 acceptance
  cases, 43 C01-C03 upstream acceptance cases, full-source compileall, and the
  14-test dense baseline.

The learner's local checkout and fresh command output remain authoritative.
Repository preparation commits do not count as local test evidence.

## P1-C04 completion

The learner-owned implementation is:

```text
src/msa_lab/reference/gathered_sparse_backward.py
```

It now contains the validated transparent Python-loop Reference for fixed
selection. Selection metadata remains non-differentiable, and the implementation
does not call autograd internally.

The read-only learning surfaces are:

```text
docs/learning/P1_C04_NUMERICS_GRADIENTS_TASK.md
docs/learning/hints/P1_C04_HINTS.md
learning_debug/phase1/test_p1_c04_debug_cases.py
learning_tasks/phase1/test_p1_c04_numerics_gradients.py
learning_transfer/phase1/test_p1_c04_low_precision_transfer.py
```

## Immediate objective

Pause local implementation after the C04 core gate and return to the webpage
handoff. Review what the Reference established, compare possible clearer
formulations tomorrow, and keep production/vectorized mechanisms deferred.
Do not begin P1-C05 until it is explicitly activated.

## Chapter checkpoints

1. C04-A — complete: contract, grouped layouts, support, selected forward replay;
2. C04-B — complete: output aggregation backward;
3. C04-C — complete: softmax plus optional LSE backward;
4. C04-D — complete: scaled score backward;
5. C04-E — complete: original-token scatter-add and gradient return;
6. C04-F — core evidence complete: float64/autograd, float32 semantics, boundary,
   upstream regression, compileall, and dense baseline. Optional low-precision
   transfer remains deferred.

## Read by default

1. `AGENTS.md`
2. `docs/course_context/CONTEXT_ROUTING.md`
3. `docs/learning/COACHING_PROTOCOL.md`
4. `docs/learning/PHASE1_CODE_TASKS.md`
5. `docs/learning/P1_C04_NUMERICS_GRADIENTS_TASK.md`
6. `src/msa_lab/reference/gathered_sparse_backward.py`
7. `src/msa_lab/reference/gathered_sparse.py` as the completed C03 forward
8. `src/msa_lab/contracts/support.py` as the completed C01 contract
9. `src/msa_lab/reference/masked_dense.py` only when semantic comparison is needed

C04 hints and detailed assertions are no longer needed by default because the
core gate has passed; inspect them only for a targeted retrospective.

## Current exclusions

Do not enter P1-C05 or later nodes. Do not implement gradients with respect to
selection metadata, custom `torch.autograd.Function`, padded/vectorized
surrogates, packed/CSR scheduling, reverse metadata, Triton/CUDA kernels,
online-softmax kernels, multi-CTA partial combine, hierarchical combine,
optimizer integration, or end-to-end sparse training.

The C01 contract rejects duplicate raw block IDs and C03 canonicalizes effective
support. P1-C04 does not create a new duplicate-slot execution contract.

## State update rule

Update this file again only when the learner explicitly activates the next
course step. Continue all later Phase 1 work on `learn/phase1`.
