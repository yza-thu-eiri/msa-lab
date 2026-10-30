# Phase 1 Correctness Practice Board

## Goal

Build independent, mathematically equivalent References for fixed-selection
sparse attention before any performance kernel is attempted.

```text
selected block IDs
→ C01 effective causal token support
→ C02 masked-dense semantic Oracle
→ C03 gathered sparse forward Reference
→ C04 numerics and manual gradients
→ C05 GPU facts and evidence
```

The learner owns the first implementation. Task cards define behavior and
checkpoints; acceptance tests judge the contract; hint files are opened only
when requested.

## Current status

| Chapter | Status | Learner-owned source | Primary proof |
|---|---|---|---|
| P1-C01 Support Contract | COMPLETE — FROZEN BASELINE | `src/msa_lab/contracts/support.py` | C01 acceptance + baseline |
| P1-C02 Masked-dense Oracle | COMPLETE — FROZEN BASELINE | `src/msa_lab/reference/masked_dense.py` | C02 acceptance + C01 + baseline |
| P1-C03 Gathered Reference | COMPLETE — FROZEN BASELINE | `src/msa_lab/reference/gathered_sparse.py` | C03 equivalence/property acceptance + C01/C02 + baseline |
| P1-C04 Numerics/Gradients | COMPLETE — FROZEN BASELINE | `src/msa_lab/reference/gathered_sparse_backward.py` | float64/autograd + float32 semantic + boundary properties |
| P1-C05 GPU facts | COMPLETE — FROZEN EVIDENCE | `benchmarks/reference/benchmark_forward.py` | smoke + CUDA Events + Ksel ledger + Profiler evidence |

`CURRENT_STATE.md` is the authoritative routing pointer. Code and fresh local
test output remain the authoritative evidence.

## Frozen Phase-1 correctness baseline

C01-C04 now form the Phase-1 correctness baseline. Their purpose is to remain
transparent mathematical/debugging References for later phases.

Do not refactor them merely to make the Python shorter, more vectorized, or more
production-like. In particular, keep the following concerns deferred until the
course explicitly unlocks them:

- padded/vectorized surrogates;
- packed/CSR scheduling;
- reverse metadata;
- custom autograd integration;
- Triton/CUDA kernels;
- online-softmax tiling;
- production sparse backward scheduling.

A later chapter may compare against these files, profile them, or use them as an
Oracle. Editing the frozen baseline requires an explicit retrospective-correction
request and fresh regression evidence.

## Fixed notation

| Symbol | Meaning |
|---|---|
| `B` | batch size |
| `N`, `Nq`, `Nk` | sequence/query/key token count; current work uses causal self-attention |
| `Hq` | query-head count |
| `Hkv` | KV-head count and GQA-group count |
| `G = Hq / Hkv` | query heads served by one KV group |
| `D` | head dimension |
| `Bk` / `block_size` | tokens per key block |
| `Ksel` | fixed selected-block slots per query/group |
| `M` | effective selected-token count for one `[b,q,hkv]` row |

Canonical Phase-1 metadata:

```text
block_ids [B,N,Hkv,Ksel] integer
```

Current rules:

- `-1` is tail padding;
- valid block IDs may be in any order;
- duplicates, out-of-range IDs, non-tail padding, and empty raw selection are rejected;
- future-only selected blocks are allowed only when another selected block leaves non-empty causal support;
- the Main Reference does not sort, deduplicate, insert a local block, or run Top-k;
- C03 canonicalizes already-valid effective token indices into ascending order;
- C04 treats selection as fixed and does not differentiate `block_ids`;
- C04 does not introduce duplicate selected-slot semantics beyond the completed C01/C03 contract.

## Completed P1-C04 checkpoints

```text
C04-A contract and selected forward-state replay
→ C04-B output aggregation backward
→ C04-C softmax and optional LSE backward
→ C04-D scaled score backward
→ C04-E original-token scatter-add
→ C04-F validation and gate evidence
```

The completed implementation is:

```text
src/msa_lab/reference/gathered_sparse_backward.py
```

## Completed P1-C05 checkpoints

```text
C05-A deterministic CUDA fixture and metadata contract
→ C05-B three-callable forward smoke and sparse correctness pair
→ C05-C CUDA Event timing with warmup and synchronization boundaries
→ C05-D count/median/min/max sample summaries
→ C05-E controlled Ksel sweep and exact effective-support ledger
→ C05-F PyTorch Profiler tables, traces, and cost attribution
```

The completed learner-owned harness and concise evidence are:

```text
benchmarks/reference/benchmark_forward.py
evidence/p1_c05_gpu_facts.md
```

The harness measures complete frozen callables. It does not optimize or move
validation/support expansion outside a Reference, and it does not claim that
the dense baseline implements ideal production GQA KV reuse.

## Validation lanes

| Lane | Meaning | Role after Phase 1 freeze |
|---|---|---|
| `learning_debug/` | deterministic debugger inputs | retrospective/debug evidence |
| `learning_tasks/` | chapter acceptance contract | frozen regression evidence |
| `tests/` | stable dense baseline | must remain green |
| `learning_transfer/` | optional low-precision maturity probe | optional; not a C04 core blocker |

## Phase 1 exit record

The C04 core gate established:

- manual fixed-selection `dQ/dK/dV` without autograd inside the implementation;
- float64 comparison against autograd;
- float32 semantic comparison against masked-dense attention;
- grouped GQA K/V accumulation;
- original-token scatter-add across queries;
- exact zero gradients outside effective support;
- one-token-support boundary behavior;
- compileall and dense baseline regression evidence.

The C05 evidence gate additionally established:

- deterministic CUDA smoke fixtures and legal prefix-selection metadata;
- masked/gathered output and LSE equivalence before measurement;
- CUDA Event timing kept separate from Profiler-instrumented spans;
- exact `min/mean/max M` support ledgers for a controlled Ksel sweep;
- theoretical main-FLOPs accounting kept distinct from observed latency;
- Dense, masked-dense, and gathered execution structures attributed through
  ATen tables and Perfetto traces;
- explicit boundaries against production sparse-kernel claims.

Phase 1 is complete and frozen. No Phase 2 chapter is prepared or active.
