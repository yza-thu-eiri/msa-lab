# Phase 1 Correctness Practice Board

## Goal

Build independent, mathematically equivalent References for fixed-selection sparse attention before any performance kernel is attempted.

```text
selected block IDs
→ C01 effective causal token support
→ C02 masked-dense semantic Oracle
→ C03 gathered sparse Reference
→ C04 numerics and gradients
```

The learner owns the first implementation. Task cards define behavior and checkpoints; acceptance tests judge the contract; hint files are opened only when requested.

## Current status

| Chapter | Status | Learner-owned source | Primary proof |
|---|---|---|---|
| P1-C01 Support Contract | COMPLETE — learner locally verified | `src/msa_lab/contracts/support.py` | C01 acceptance + baseline |
| P1-C02 Masked-dense Oracle | COMPLETE — learner locally verified | `src/msa_lab/reference/masked_dense.py` | C02 acceptance + C01 + baseline |
| P1-C03 Gathered Reference | COMPLETE — learner locally verified | `src/msa_lab/reference/gathered_sparse.py` | C03 equivalence/property acceptance + C01/C02 + baseline |
| P1-C04 Numerics/Gradients | PREPARED NEXT / LOCKED | not active | future task card |
| P1-C05 GPU facts | LOCKED | not active | evidence task |

`CURRENT_STATE.md` is the authoritative routing pointer. Code and fresh local test output remain the authoritative evidence.

The complete P1-C03 assignment passed its core gate. Return to the webpage GPT for P1-C04 theory; do not begin local P1-C04 code, optimize the Reference, or design the production GPU scheduler from this state.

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
- C03 may canonicalize already-valid effective token indices into ascending order;
- C03 must gather only supported K/V rows and must not call C02 as its implementation path.

## Exercise loop

```text
read contract
→ explain one example row by hand
→ write one checkpoint attempt
→ run one diagnostic or narrow acceptance subset
→ inspect the first failure
→ request only the needed hint level
→ patch locally
→ pass chapter acceptance
→ pass C01/C02/compile/baseline
```

## Validation lanes

| Lane | Meaning | Can fail during learning? |
|---|---|---|
| `learning_debug/` | deterministic debugger inputs | yes |
| `learning_tasks/` | chapter acceptance contract | yes, until checkpoint complete |
| `tests/` | stable dense baseline | should remain green |
| `learning_transfer/` | next-maturity robustness probes | yes; not a core blocker |

## Chapter exit report

Record:

- current gate and checkpoint;
- changed learner-owned source;
- exact commands and observed results;
- one `[b,q,hkv]` row from support mask through selected indices and gathered K/V;
- selected score/probability/O/LSE shapes;
- first real bug and its cause;
- equivalence evidence against C02;
- one production concern deliberately deferred.
