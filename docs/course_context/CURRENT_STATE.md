# Current MSA Course State

```yaml
project: MiniMax Sparse Attention reproduction and learning
repository: yza-thu-eiri/msa-lab
branch: learn/phase1
hardware_target: RTX A4000 16GB / SM86
active_phase: P1
active_chapter: P1-C03
prepared_next_chapter: P1-C04
current_checkpoint: P1-C03 core gate confirmed; awaiting P1-C04 webpage theory
status: awaiting_webpage_handoff
c01_gate: confirmed_by_learner_local_validation
c02_gate: confirmed_by_fresh_local_validation
c03_gate: confirmed_by_fresh_local_validation
c03_web_theory: complete
branch_model: one_cumulative_branch_per_phase
learning_mode: learner_first_attempt_then_incremental_review
```

## Branch model

`learn/phase1` is the only active Phase 1 development line. Chapter changes do not create new branches. This file records the active chapter and checkpoint; immutable commits or tags record completed milestones.

Legacy chapter-named branches are not authoritative routing targets and must not receive new work.

## Confirmed C03 source snapshot

At closure of P1-C03:

- P1-C01 support construction is complete and remains the upstream metadata and effective-support contract;
- P1-C02 masked-dense GQA Oracle is complete and remains the semantic comparison path for C03;
- `src/msa_lab/reference/gathered_sparse.py` is the learner-owned gathered sparse Reference completed in learner commit `29349a4`, followed by a Codex-marked readability-only closure refinement;
- C03 diagnostic, C03 acceptance, C01 acceptance, C02 acceptance, compileall, and the dense baseline passed with fresh local evidence;
- one `[b, query, hkv]` row was traced from raw metadata through support, selected indices, gathered K/V, scores, probabilities, O, LSE, and contiguous Hq writeback;
- MiniMax production scheduling, online-softmax kernels, partial combine, and backward remain explicitly deferred.

The learner's local checkout and fresh command output remain authoritative.

## Webpage theory handoff

P1-C03 webpage theory is complete. The learner has covered:

1. C02 validates masked-dense support semantics, while C03 validates selected-only gather and computation;
2. effective support is logically ragged across `[batch, query, KV-group]` rows;
3. the transparent Python-loop Reference is deliberately not the production GPU execution strategy;
4. large-scale execution can preserve block-level regularity with selected-block tiles, local masks, online softmax, and later partial combine;
5. canonical ascending token indices improve determinism but must never repair or hide invalid raw block metadata;
6. gathered K/V, selected scores, probabilities, O, and LSE must remain equivalent to C02 for every valid selection.

Do not restart the C03 theory or implementation exercise by default. Return to the webpage GPT for P1-C04 numerics/gradient theory.

## Immediate objective

Begin P1-C04 theory on the webpage GPT. Keep local P1-C04 code work locked until that theory handoff is completed and repository state is explicitly reactivated.

The completed P1-C03 Reference remains in:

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

This local chapter is complete at the current learning level. Do not automatically begin P1-C04 code from this state.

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

Do not enter local P1-C04 or later nodes until the webpage theory handoff is completed and state is explicitly reactivated. Do not implement padded/vectorized surrogates, packed/CSR scheduling, Index Branch, Top-k, KL, warmup, Triton/CUDA kernels, manual backward, online-softmax kernels, multi-CTA partial combine, or hierarchical combine.

The logical ragged support in C03 is not permission to design the production GPU scheduler during this chapter.

## State update rule

Update this file again only after the learner completes the P1-C04 webpage theory handoff or explicitly asks to reactivate local work. Continue all later Phase 1 work on `learn/phase1`.
