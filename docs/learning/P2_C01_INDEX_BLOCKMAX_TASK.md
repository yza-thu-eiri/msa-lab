# P2-C01 Code Exercise — Index Token Score + Causal BlockMax

## Status / activation boundary

This task package is **prepared but not active**.

Do not create or edit learner-owned Phase 2 source until `CURRENT_STATE.md` explicitly marks `P2-C01` active after learner instruction.

Planned learner-owned source after activation:

```text
src/msa_lab/reference/index_blockmax.py
```

Read-only evidence prepared in advance:

```text
learning_tasks/phase2/test_p2_c01_index_blockmax.py
learning_debug/phase2/test_p2_c01_debug_cases.py
```

The acceptance file is a contract, not an answer sheet. Do not inspect detailed assertions before the learner's first meaningful attempt unless an observed failure or explicit request requires it.

## Chapter question

> Phase 1 can execute fixed support. How do we cheaply assign a relevance score to every causal key block for each query and GQA group?

## Whole Phase 2 position

```text
x_attn
-> Index Q/K
-> token relevance
-> causal BlockMax       <- P2-C01
-> Top-k/local/canonical <- P2-C02
-> Phase 1 Main          <- P2-C03
```

C01 does **not** implement Top-k, forced local, KL, warmup, training, or production kernels.

## Mathematical contract

Projected Index shapes:

```text
Qidx [B,N,Hkv,didx]
Kidx [B,N,1,didx]
```

Token relevance:

```text
Sidx[b,q,g,k]
= dot(Qidx[b,q,g], Kidx[b,k,0]) / sqrt(didx)
```

Causal block relevance:

```text
Midx[b,q,g,block]
= max Sidx[b,q,g,k]
  over k inside that block with k <= q
```

If a block contains no causally visible key token for query `q`, its score is `-inf`.

Output:

```text
Midx [B,N,Hkv,Nb]
Nb = ceil(N / block_size)
```

## Implementation boundary for the first Reference

The first transparent Reference should isolate the mathematical scoring/reduction problem rather than immediately forcing model integration.

Planned public function:

```python
causal_index_blockmax(
    q_idx: torch.Tensor,
    k_idx: torch.Tensor,
    *,
    block_size: int,
) -> torch.Tensor
```

Required input semantics:

```text
q_idx [B,N,Hkv,didx]
k_idx [B,N,1,didx]
```

This keeps C01's first code exercise focused on:

```text
Q/K score construction
-> causal visibility
-> N -> block decomposition
-> max reduction
```

The projection from `x_attn` to `Qidx/Kidx` remains part of C01 theory/shape reasoning, while model-owned projection modules are integrated when the repository surface is opened in C03. If the learner and coach decide during C01 activation that a tiny projection wrapper is pedagogically useful, add it only after the core Reference is understood and green; do not silently enlarge this prepared contract.

The final architecture still uses:

```text
Qidx = stopgrad(x_attn) Wq_idx
Kidx = stopgrad(x_attn) Wk_idx
```

C01 treats `stopgrad` as an interface fact. Gradient-ownership evidence belongs to C04.

## Before coding

When C01 activates, first finalize one tiny Phase-wide teaching fixture that can be reused across C01-C04.

Before implementation, the learner should be able to answer for one row:

1. What is `Qidx[q,g]`?
2. Which Kidx tokens exist in each key block?
3. What are their scaled dot-product token scores?
4. Which tokens are causally visible at this query?
5. Which score wins BlockMax for each block?
6. Which block must become `-inf` because it has no visible token?

Do not open the acceptance assertions to perform this hand calculation.

## Implementation-readiness check

Before demanding an independent code attempt, identify the actual blocker.

### If the learner understands both algorithm and PyTorch operations

Implement directly.

### If the learner understands the algorithm but not an operation

Bridge only the missing primitive, for example:

- `matmul` / elementwise dot and reduction axes;
- broadcasting the singleton Kidx group axis;
- creating causal token positions on the correct device;
- reshaping/padding the key axis into blocks;
- `max(dim=...)` behavior;
- creating `-inf` with the correct dtype/device.

Use a minimal isolated example, then return to the Reference.

### If decomposition itself is unclear

Restore this local map:

```text
q_idx / k_idx
-> token scores [B,N,Hkv,N]
-> causal-invalid entries = -inf
-> block view / block loop
-> max over token-within-block
-> Midx [B,N,Hkv,Nb]
```

Learner-first does not mean blank-page-first.

## Checkpoint C01-A — Public contract and exact token scoring

Required contract:

- `q_idx` and `k_idx` are rank 4;
- batch, sequence, and `didx` dimensions agree;
- `k_idx.shape[2] == 1` to express shared Index K;
- tensors are floating-point, same dtype, and same device;
- `B`, `N`, `Hkv`, `didx`, and `block_size` are positive;
- output dtype/device follow inputs.

Required mathematics:

```text
score = dot(q_idx, shared k_idx) / sqrt(didx)
```

Do not use Main `Hq` here. Index has one Q head per `Hkv` group.

Suggested first debugger command after the learner scaffold exists:

```bash
.venv/bin/python -m pytest -q -s \
  learning_debug/phase2/test_p2_c01_debug_cases.py::test_debug_exact_token_score_and_partial_current_block
```

## Checkpoint C01-B — Causal visibility and BlockMax

For every `[b,q,g,block]`:

1. consider only tokens inside that key block;
2. clip the final partial block at sequence length;
3. keep only keys satisfying `k <= q`;
4. return the maximum visible token score;
5. return `-inf` if that block has no visible key token.

Important properties:

- current block uses only its causal prefix;
- future-only blocks are `-inf`;
- the final partial block is clipped correctly;
- different Index Q groups can score the same shared Kidx differently;
- no softmax/exp is used in C01;
- no Top-k is used in C01.

Narrow acceptance command:

```bash
.venv/bin/python -m pytest -q learning_tasks/phase2/test_p2_c01_index_blockmax.py
```

## Checkpoint C01-C — Explainability / learning annotation

Once the math is green, perform a short learner-driven annotation pass on the Reference.

High-value comments should preserve things such as:

```text
[B,N,Hkv,N] token relevance
why the key axis is grouped into blocks
why max is over token-within-block
why future-only block remains -inf
why Kidx has singleton group axis
```

Do not add comments that merely say `reshape tensor` or `compute max`.

If a genuinely new PyTorch API was learned, add a compact entry to:

```text
docs/learning/PYTORCH_PHASE2_NOTES.md
```

## C01 gate

After activation and implementation:

```bash
.venv/bin/python -m pytest -q learning_tasks/phase2/test_p2_c01_index_blockmax.py
.venv/bin/python -m compileall -q src
.venv/bin/python -m pytest -q
```

The root pytest command only covers stable `tests/`; the Phase 2 acceptance file is run explicitly.

## What good looks like

A good C01 Reference is:

- mathematically exact and hand-checkable;
- explicit about causal/no-visible behavior;
- transparent enough to map code blocks back to the formula;
- deliberate about dtype/device and shared K semantics;
- simple enough to debug without production-style vectorization.

It does not need to be fast.

## Delivery to C02

```text
Midx [B,N,Hkv,Nb]
+ visible/no-visible block semantics
+ deterministic shape/dtype/device contract
+ one hand-computed teaching fixture
+ tiny Index complexity reasoning
```

C02 alone turns these block scores into Top-k/current-local/canonical selection metadata.

## Deferred concerns

Record but do not implement in C01:

- Top-k and deterministic tie policy;
- current-local insertion;
- canonical `block_ids` / `valid_count`;
- KL / teacher-student routing supervision;
- warmup/sparse control;
- model-level Index projection integration;
- large-N efficiency;
- Triton/CUDA Index kernels;
- hierarchical/coarse-to-fine Index ideas.
