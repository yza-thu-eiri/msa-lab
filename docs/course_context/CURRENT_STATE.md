# Current MSA Course State

```yaml
project: MiniMax Sparse Attention reproduction and learning
repository: yza-thu-eiri/msa-lab
branch: learn/phase1
hardware_target: RTX A4000 16GB / SM86
active_phase: P1
active_chapter: P1-C03
prepared_next_chapter: P1-C04
current_checkpoint: P1-C03-A learner implementation planning
status: in_progress
c01_gate: confirmed_by_learner_local_validation
c02_gate: confirmed_by_fresh_local_validation
c03_gate: active
c03_web_theory: complete
branch_model: one_cumulative_branch_per_phase
learning_mode: learner_first_attempt_then_incremental_review
```

## Branch model

`learn/phase1` is the only active Phase 1 development line. Chapter changes do not create new branches. This file records the active chapter and checkpoint; immutable commits or tags record completed milestones.

Legacy chapter-named branches are not authoritative routing targets and must not receive new work.

## Current source snapshot

At activation of P1-C03:

- P1-C01 support construction is complete and remains the upstream metadata and effective-support contract;
- P1-C02 masked-dense GQA Oracle is complete and remains the semantic comparison path for C03;
- `src/msa_lab/reference/gathered_sparse.py` is a learner-owned scaffold containing only the public interface, contract documentation, TODO checkpoints, and `NotImplementedError`;
- the C03 task card, acceptance tests, one focused debugger driver, and progressive hints are prepared;
- no C03 implementation result or C03 test success has been observed yet.

The learner's local checkout and fresh command output remain authoritative.

## Webpage theory handoff

P1-C03 webpage theory is complete. The learner has covered:

1. C02 validates masked-dense support semantics, while C03 validates selected-only gather and computation;
2. effective support is logically ragged across `[batch, query, KV-group]` rows;
3. the transparent Python-loop Reference is deliberately not the production GPU execution strategy;
4. large-scale execution can preserve block-level regularity with selected-block tiles, local masks, online softmax, and later partial combine;
5. canonical ascending token indices improve determinism but must never repair or hide invalid raw block metadata;
6. gathered K/V, selected scores, probabilities, O, and LSE must remain equivalent to C02 for every valid selection.

Do not restart the full theory lesson by default. Begin from the active C03 task card and the learner's first implementation reasoning.

## Immediate objective

Complete the entire P1-C03 gathered sparse Main Reference in:

```text
src/msa_lab/reference/gathered_sparse.py
```

Chapter scope:

1. C03-A — validate the input contract, consume C01 support, group Q, and allocate model-facing O/LSE storage;
2. C03-B — extract canonical effective token indices per row and gather only the corresponding K/V rows;
3. C03-C — compute selected-token scores, key-axis softmax, natural-log LSE, and value aggregation;
4. C03-D — write group results back into contiguous model-facing Hq order;
5. C03-E — prove equivalence and invariance properties against C02;
6. preserve C01, C02, compile, and dense baseline evidence.

This is one complete local chapter handoff. Execute it checkpoint by checkpoint; do not reduce it to only `torch.nonzero`, and do not enter P1-C04 before the C03 core gate is confirmed.

## Read by default

1. `docs/course_context/CONTEXT_ROUTING.md`
2. `docs/learning/COACHING_PROTOCOL.md`
3. `docs/learning/PHASE1_CODE_TASKS.md`
4. `docs/learning/P1_C03_GATHERED_REFERENCE_TASK.md`
5. `src/msa_lab/reference/gathered_sparse.py`
6. `src/msa_lab/contracts/support.py` as the completed C01 contract
7. `src/msa_lab/reference/masked_dense.py` as the completed C02 semantic Oracle

Do not open C03 hints or detailed C03 acceptance assertions before the learner's first meaningful attempt unless explicitly requested or one observed failure requires one specific assertion.

## Current exclusions

Do not enter P1-C04 or later nodes. Do not implement padded/vectorized surrogates, packed/CSR scheduling, Index Branch, Top-k, KL, warmup, Triton/CUDA kernels, manual backward, online-softmax kernels, multi-CTA partial combine, or hierarchical combine.

The logical ragged support in C03 is not permission to design the production GPU scheduler during this chapter.

## State update rule

Update this file again only after the learner explicitly confirms a C03 checkpoint or chapter-gate result, or asks to synchronize repository state. Do not infer gate completion from code presence alone. Continue all later Phase 1 work on `learn/phase1`.
