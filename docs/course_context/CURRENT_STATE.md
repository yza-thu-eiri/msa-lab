# Current MSA Course State

```yaml
project: MiniMax Sparse Attention reproduction and learning
repository: yza-thu-eiri/msa-lab
branch: learn/p1-c01-c02
hardware_target: RTX A4000 16GB / SM86
active_phase: P1
active_chapter: P1-C01
prepared_next_chapter: P1-C02
current_checkpoint: P1-C01-B/C learner implementation and validation
status: in_progress
c01_gate: not_confirmed
c02_gate: blocked_by_c01
learning_mode: learner_first_attempt_then_incremental_review
```

## Current source snapshot

At the latest remote review:

- `validate_fixed_block_ids(...)` has a learner implementation attempt.
- `block_ids_to_group_mask(...)` has a first vectorized block-to-token/scatter attempt.
- the public mask-building entry point still needs its raw-metadata validation path and final empty-effective-support gate verified;
- `masked_dense_gqa(...)` is still a P1-C02 scaffold that raises `NotImplementedError`;
- no new test result was produced by the web review environment.

The learner's local checkout and fresh command output are authoritative if they are newer than this snapshot.

## Immediate objective

Complete P1-C01 as a clear semantic Reference:

1. make the public entry point enforce the raw metadata contract;
2. preserve exact block-to-token and causal semantics;
3. reject every `[b,q,g]` row with empty effective support;
4. pass the P1-C01 acceptance suite;
5. preserve compile and dense baseline tests;
6. optionally run transfer checks to expose the next device/dtype concern.

Only after steps 1–5 are confirmed should P1-C02 implementation begin.

## Learning objective

The current target is not production optimization. It is to be able to explain:

- what each tensor dimension means;
- the difference between raw block metadata, selected token support, and effective causal support;
- why invalid metadata must be rejected at the public boundary;
- why a mathematically correct Reference is needed before sparse kernels.

After semantic correctness, improve one dimension at a time: readability, PyTorch robustness, device/dtype behavior, then performance awareness.

## Read by default

1. `docs/course_context/CONTEXT_ROUTING.md`
2. `docs/learning/COACHING_PROTOCOL.md`
3. `docs/learning/PHASE1_CODE_TASKS.md`
4. `docs/learning/P1_C01_SUPPORT_TASK.md`
5. current source and C01 tests

Do not read C02 hints or future-phase materials during C01 unless the learner explicitly asks for comparison.

## Current exclusions

Do not enter P1-C03 or later nodes. Do not implement Index Branch, Top-k, selected-support KL, warmup, Triton kernels, reverse metadata, manual backward, or hierarchical/pipelined combine.

The hierarchical/pipelined partial-combine direction remains a future idea only.

## State update rule

Update this file only after the learner explicitly confirms a checkpoint result or asks to synchronize repository state. Do not infer gate completion from code presence alone.
