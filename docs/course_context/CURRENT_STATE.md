# Current MSA Course State

```yaml
project: MiniMax Sparse Attention reproduction and learning
repository: yza-thu-eiri/msa-lab
branch: learn/p1-c01-c02
hardware_target: RTX A4000 16GB / SM86
active_phase: P1
active_chapter: P1-C02
prepared_next_chapter: P1-C03
current_checkpoint: P1-C02-A learner implementation planning
status: in_progress
c01_gate: confirmed_by_learner_local_validation
c02_gate: active
c02_web_theory: complete
learning_mode: learner_first_attempt_then_incremental_review
```

## Current source snapshot

At the latest remote review:

- `validate_fixed_block_ids(...)` contains the learner implementation used by P1-C01;
- `block_ids_to_group_mask(...)` validates raw metadata, materializes exact selected-token support, applies causal intersection, and rejects empty effective-support rows;
- the learner explicitly reported P1-C01 completed and locally verified before activating C02;
- `masked_dense_gqa(...)` remains a P1-C02 scaffold that raises `NotImplementedError`;
- the C02 task card, acceptance tests, debugger cases, and hints already exist on this branch;
- no C02 test result has yet been produced or observed.

The learner's local checkout and fresh command output remain authoritative.

## Webpage theory handoff

P1-C02 webpage theory is complete. The learner has covered:

1. `Q [B,N,Hq,D]`, `K/V [B,N,Hkv,D]`, and `O/LSE` layouts;
2. contiguous GQA mapping `g(h) = floor(h / G)` with `G = Hq / Hkv`;
3. why heads in one KV group share K, V, and support but retain head-specific scores, probabilities, outputs, and LSE;
4. how the C01 group mask `[B,N,Hkv,N]` maps to query-head or grouped-score axes;
5. why invalid logits use `-inf`, why softmax normalizes over keys, and why empty support must be rejected in C01;
6. masked-dense O/LSE semantics;
7. Oracle independence, hand-written golden fixtures, dense-limit checks, invariance checks, no-op cases, and genuine failure cases.

Do not restart the full theory lesson by default. Begin local work from the C02 task card and the learner's implementation reasoning.

## Immediate objective

Complete the entire P1-C02 masked-dense Oracle through checkpoints A-E in:

```text
src/msa_lab/reference/masked_dense.py
```

Chapter scope:

1. C02-A — validate input contracts and derive an explicit grouped GQA view;
2. C02-B — compute full scaled query-key scores while preserving semantic axes;
3. C02-C — consume the C01 group mask and align/broadcast it over within-group query heads;
4. C02-D — compute stable probabilities, natural-log LSE, and value aggregation;
5. C02-E — restore model-facing `Hq` order for output and LSE;
6. pass the C02 acceptance suite;
7. preserve compile, C01, and dense baseline tests;
8. record transfer and production concerns without implementing them.

This is one complete local chapter handoff. Do not reduce the assignment to only raw dense scores, but still execute it checkpoint by checkpoint under the learner-first coaching protocol.

## Read by default

1. `docs/course_context/CONTEXT_ROUTING.md`
2. `docs/learning/COACHING_PROTOCOL.md`
3. `docs/learning/PHASE1_CODE_TASKS.md`
4. `docs/learning/P1_C02_MASKED_DENSE_TASK.md`
5. `src/msa_lab/reference/masked_dense.py`
6. `src/msa_lab/contracts/support.py` only as the upstream C01 contract

Do not open C02 hints or detailed acceptance-test assertions before the learner's first meaningful attempt unless the learner explicitly requests them.

## Current exclusions

Do not enter P1-C03 or later nodes. Do not implement sparse gather, Index Branch, Top-k, selected-support KL, warmup, Triton kernels, reverse metadata, manual backward, online softmax/partial combine, or hierarchical/pipelined combine.

The hierarchical/pipelined partial-combine direction remains a future idea only.

## State update rule

Update this file again only after the learner explicitly confirms the C02 gate result or asks to synchronize repository state. Do not infer gate completion from code presence alone.
