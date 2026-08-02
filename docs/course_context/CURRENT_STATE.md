# Current MSA Course State

```yaml
project: MiniMax Sparse Attention reproduction and learning
repository: yza-thu-eiri/msa-lab
branch: learn/phase1
hardware_target: RTX A4000 16GB / SM86
active_phase: P1
active_chapter: P1-C04
prepared_next_chapter: P1-C05
current_checkpoint: P1-C04 scaffold prepared; learner begins C04-A contract and forward-state replay
status: ready_for_local_learning
c01_gate: confirmed_by_learner_local_validation
c02_gate: confirmed_by_fresh_local_validation
c03_gate: confirmed_by_fresh_local_validation
c04_gate: active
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
- C01, C02, C03, compileall, and the dense baseline were previously confirmed
  with fresh learner-local evidence;
- the learner completed the P1-C04 webpage theory handoff covering grouped GQA
  gradients, softmax/LSE backward, gather scatter-add, and the three-layer
  validation strategy.

The learner's local checkout and fresh command output remain authoritative.
Repository preparation commits do not count as local test evidence.

## P1-C04 activation

P1-C04 is now active. The learner-owned implementation scaffold is:

```text
src/msa_lab/reference/gathered_sparse_backward.py
```

It intentionally contains only:

- the public backward interface;
- the `AttentionGradients` result contract;
- input/output shape documentation;
- checkpoint boundaries;
- `NotImplementedError`.

No manual gradient logic has been implemented by repository preparation.

The read-only learning surfaces are:

```text
docs/learning/P1_C04_NUMERICS_GRADIENTS_TASK.md
docs/learning/hints/P1_C04_HINTS.md
learning_debug/phase1/test_p1_c04_debug_cases.py
learning_tasks/phase1/test_p1_c04_numerics_gradients.py
learning_transfer/phase1/test_p1_c04_low_precision_transfer.py
```

## Immediate objective

Begin C04-A locally:

1. verify branch and environment;
2. read the active task card and scaffold;
3. explain the public contract and one `[b,query,hkv]` gradient row;
4. implement only validation, grouped views, support consumption, selected
   forward-state replay, and zero gradient storage;
5. run the focused C04 debugger and inspect the first failure before advancing.

Do not implement the complete backward in one patch.

## Chapter checkpoints

1. C04-A — contract, grouped layouts, support, selected forward-state replay;
2. C04-B — output aggregation backward;
3. C04-C — softmax plus optional LSE backward;
4. C04-D — scaled score backward;
5. C04-E — original-token scatter-add and complete gradient return;
6. C04-F — float64, float32 semantic, boundary, and optional low-precision
   evidence.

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

Do not open C04 hints or detailed acceptance assertions before the learner's
first meaningful attempt unless explicitly requested or an observed failure
requires one specific item.

## Current exclusions

Do not enter P1-C05 or later nodes. Do not implement gradients with respect to
selection metadata, custom `torch.autograd.Function`, padded/vectorized
surrogates, packed/CSR scheduling, reverse metadata, Triton/CUDA kernels,
online-softmax kernels, multi-CTA partial combine, hierarchical combine,
optimizer integration, or end-to-end sparse training.

The C01 contract rejects duplicate raw block IDs and C03 canonicalizes effective
support. P1-C04 does not create a new duplicate-slot execution contract.

## State update rule

Update this file again only after the learner reports fresh C04 checkpoint or
chapter-gate evidence and explicitly asks to synchronize progress. Continue all
later Phase 1 work on `learn/phase1`.
