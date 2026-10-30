# P1-C04 Freeze Record

## Purpose

This file records the frozen Phase-1 correctness baseline after completion of
P1-C04. It is a routing and preservation record, not new implementation work.

The baseline consists of the completed C01-C04 transparent References plus the
Phase-1 PyTorch review notes.

## Frozen learner-owned sources

| Chapter | File | Frozen blob SHA |
|---|---|---|
| P1-C01 | `src/msa_lab/contracts/support.py` | `f9fb3cc150d6d2787c23a28eaed8058f6cd67f4d` |
| P1-C02 | `src/msa_lab/reference/masked_dense.py` | `9e78366bae2317b1b4db5f7e444f8d08573684e1` |
| P1-C03 | `src/msa_lab/reference/gathered_sparse.py` | `a254b9dee599d931627c27ac29a86733d3ecfab3` |
| P1-C04 | `src/msa_lab/reference/gathered_sparse_backward.py` | `c482d4e01736ed2a5af0e9750e66184e70de2347` |

Review notes at freeze:

```text
docs/learning/PYTORCH_PHASE1_NOTES.md
e852ca9476b175118dbf276c116de46ca01adf95
```

## What this baseline establishes

### C01

- fixed selected-block metadata contract;
- tail `-1` padding semantics;
- duplicate/out-of-range/non-tail-padding rejection;
- block-to-token expansion;
- exact effective causal token support;
- non-empty support guarantee.

### C02

- masked-dense causal GQA semantic Oracle;
- explicit `Hq = Hkv * G` grouping;
- dense score layout and GQA broadcasting;
- support masking with `-inf`;
- key-axis softmax and natural-log LSE.

### C03

- selected-only gathered sparse forward Reference;
- row-local effective selected-token count `M`;
- gathered K/V semantics;
- selected score/probability/LSE/output computation;
- grouped-to-model head layout recovery.

### C04

- transparent manual fixed-selection backward;
- replay of selected forward state;
- output aggregation backward;
- softmax backward without explicit Jacobian;
- optional differentiable LSE gradient path;
- scaled-score `dQ/dK`;
- GQA-shared K/V accumulation;
- original-token K/V scatter-add across queries;
- exact zero gradients outside effective support.

## Confirmed core evidence

The C04 core gate was confirmed by fresh learner-local validation before this
freeze:

```text
2 focused C04 debugger cases
7 C04 acceptance cases
43 C01-C03 upstream acceptance cases
full-source compileall
14 dense baseline tests
```

The repository does not claim a new benchmark, profiler, low-precision, or GPU
performance result as part of this freeze.

Optional low-precision transfer remains deferred and is not a blocker for the
C04 core baseline.

## Legacy Phase-1 packet erratum

The archived Phase-1 packet contains one stale sentence in:

```text
P1/00_PHASE1_INDEX.md
```

It lists `manual backward` under “当前不做”. That line is obsolete and must not
be used for current routing.

The same packet's newer handbook and dedicated P1-C04 chapter explicitly place
fixed-selection numerics/LSE/gradient work in Phase 1, which matches the current
repository task cards and completed implementation.

Current authoritative interpretation:

```text
Phase 1 includes the transparent fixed-selection manual backward Reference.
Production backward kernels/scheduling remain deferred to later phases.
```

This erratum supersedes the stale index sentence without rewriting the archived
course packet in place.

## Freeze policy

C01-C04 are now correctness References, not optimization targets.

Do not edit them merely to:

- reduce Python loops;
- shorten variable names;
- deduplicate validation helpers;
- replace transparent indexing with packed/vectorized execution;
- introduce custom autograd;
- fuse operations;
- add Triton/CUDA kernels;
- introduce reverse metadata or production scheduling.

Those concerns belong to later course maturity levels.

A frozen source may be reopened only when the learner explicitly requests a
retrospective correction. Any reopened change must identify the affected
contract and re-run fresh regression evidence before the baseline is frozen
again.

## Next state

```text
P1-C01 ... P1-C04: COMPLETE / FROZEN
P1-C05: PREPARED / NOT ACTIVE
```

Do not start P1-C05 automatically. Activation requires an explicit learner
request and a corresponding `CURRENT_STATE.md` update.
