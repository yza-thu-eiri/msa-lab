# Current MSA Course State

```yaml
project: MiniMax Sparse Attention reproduction and learning
repository: yza-thu-eiri/msa-lab
branch: learn/p1-c01-c02
hardware_target: RTX A4000 16GB / SM86
active_phase: P1
active_chapter: P1-C02
prepared_next_chapter: P1-C03
current_checkpoint: P1-C02 core gate confirmed; awaiting webpage handoff
status: complete_at_current_learning_level
c01_gate: confirmed_by_learner_local_validation
c02_gate: confirmed_by_fresh_local_validation
c02_web_theory: complete
learning_mode: learner_first_attempt_then_incremental_review
```

## Current source snapshot

At the latest local and remote review:

- `validate_fixed_block_ids(...)` contains the learner implementation used by P1-C01;
- `block_ids_to_group_mask(...)` validates raw metadata, materializes exact selected-token support, applies causal intersection, and rejects empty effective-support rows;
- `masked_dense_gqa(...)` now completes checkpoints A-E and returns model-facing `O [B,N,Hq,D]` and natural-log `LSE [B,N,Hq]`;
- the learner's first complete C02 attempt is committed as `b0a3c93` on `learn/p1-c01-c02`;
- the C02 task card, acceptance tests, debugger cases, and hints already exist on this branch;
- fresh C02 acceptance, C01 acceptance, `compileall src`, and dense baseline commands all completed successfully in the current environment;
- no C02 transfer probe currently exists under `learning_transfer/phase1`, so the module is complete at the current Reference-learning level but is not production-ready.

The learner's local checkout and fresh command output remain authoritative.

## Webpage theory handoff

P1-C02 webpage theory and the local core gate are complete. The learner has covered and implemented:

1. `Q [B,N,Hq,D]`, `K/V [B,N,Hkv,D]`, and `O/LSE` layouts;
2. contiguous GQA mapping `g(h) = floor(h / G)` with `G = Hq / Hkv`;
3. why heads in one KV group share K, V, and support but retain head-specific scores, probabilities, outputs, and LSE;
4. how the C01 group mask `[B,N,Hkv,N]` maps to query-head or grouped-score axes;
5. why invalid logits use `-inf`, why softmax normalizes over keys, and why empty support must be rejected in C01;
6. masked-dense O/LSE semantics;
7. Oracle independence, hand-written golden fixtures, dense-limit checks, invariance checks, no-op cases, and genuine failure cases.

Do not restart the full theory lesson by default. Return to the webpage GPT for P1-C03 gathered-reference theory before activating the next local chapter.

## Immediate objective

Preserve the confirmed P1-C02 masked-dense Oracle and hand its evidence back to the webpage GPT:

```text
src/msa_lab/reference/masked_dense.py
```

Confirmed chapter scope:

1. C02-A — validate input contracts and derive an explicit grouped GQA view;
2. C02-B — compute full scaled query-key scores while preserving semantic axes;
3. C02-C — consume the C01 group mask and align/broadcast it over within-group query heads;
4. C02-D — compute stable probabilities, natural-log LSE, and value aggregation;
5. C02-E — restore model-facing `Hq` order for output and LSE;
6. pass the C02 acceptance suite;
7. preserve compile, C01, and dense baseline tests;
8. record transfer and production concerns without implementing them.

This is a completed local chapter handoff at the current Reference-learning level. Do not activate or implement P1-C03 until the learner returns from the webpage theory handoff and explicitly requests the next local chapter.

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
