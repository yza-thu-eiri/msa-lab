# P1-C04 Code Exercise — Numerics and Manual Gradients

## Prerequisite

Begin only after the learner has passed the P1-C01, P1-C02, and P1-C03 core gates on their current learning branch. Collect fresh local output for all three upstream acceptance suites, the source compile check, and the stable repository baseline before starting C04.

Required upstream evidence:

```text
P1-C01 effective causal support
P1-C02 masked-dense semantic Oracle
P1-C03 gathered sparse forward Reference
```

Learner-owned source for this chapter:

```text
src/msa_lab/reference/gathered_sparse_backward.py
```

Treat as read-only evidence:

```text
learning_tasks/phase1/test_p1_c04_numerics_gradients.py
learning_debug/phase1/test_p1_c04_debug_cases.py
src/msa_lab/reference/gathered_sparse.py
src/msa_lab/reference/masked_dense.py
src/msa_lab/contracts/support.py
```

## Goal

Implement a transparent manual backward for fixed-selection gathered sparse GQA:

```python
import torch
from msa_lab.reference.gathered_sparse_backward import AttentionGradients

def gathered_sparse_gqa_backward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_ids: torch.Tensor,
    grad_output: torch.Tensor,
    grad_lse: torch.Tensor | None = None,
    *,
    block_size: int,
) -> AttentionGradients: ...
```

Expected layouts:

```text
Q, dQ        [B,N,Hq,D]
K, V, dK,dV  [B,N,Hkv,D]
block_ids     [B,N,Hkv,Ksel]
grad_output   [B,N,Hq,D]
grad_lse      [B,N,Hq] or None
G             = Hq / Hkv
```

The implementation is a mathematical and debugging Reference. It is not a
custom autograd operator, fused kernel, vectorized production path, or memory
optimization exercise.

## Scope boundary

This repository's C01 metadata contract rejects duplicate raw block IDs and C03
canonicalizes effective token support. Therefore P1-C04 does not introduce a
new duplicate-slot execution contract. Validate scatter-add across different
queries that select the same original token; defer explicit duplicate-slot
metadata to a later chapter.

Do not implement:

- gradients with respect to `block_ids` or selection decisions;
- `torch.autograd.Function` integration;
- padded/vectorized or packed/CSR execution;
- Triton/CUDA kernels;
- reverse metadata tables;
- online-softmax tiling or partial combine;
- optimizer or end-to-end training integration.

## After theory teaching, before coding

After the tutor has taught the C04 mechanisms in the Start Card, explain these questions in your own words:

1. Which axes are retained and contracted when differentiating `O = P @ V`?
2. Why does one selected V row receive contributions from all G query heads?
3. Why does one score affect every probability in the same softmax row?
4. Why do selected K/V gradients need scatter-add into original token positions?
5. What is different between an LSE saved for reconstruction and an LSE that
   receives an upstream gradient?

## Checkpoint C04-A — Contract and forward-state replay

- validate tensor rank, shapes, floating dtype, common dtype/device, positive D,
  positive block size, GQA divisibility, and upstream-gradient layouts;
- require `grad_output` to match Q's shape, dtype, and device;
- require `grad_lse` to be `None` or `[B,N,Hq]` on the same dtype/device;
- require `block_ids` to be on the same device as Q/K/V;
- consume C01 effective support without weakening or duplicating its metadata
  validation;
- group Q and model-facing gradients as `[B,N,Hkv,G,D]`;
- for one `[b,query,hkv]` row, recover canonical selected indices `[M]` and
  replay selected K/V, scores, probabilities, and LSE-compatible state;
- allocate zero-initialized model-facing `dQ`, `dK`, and `dV` storage.

First debugger observations:

```text
selected indices [M]
Q group         [G,D]
selected K/V    [M,D]
scores/P        [G,M]
grad O group    [G,D]
grad LSE group  [G] or absent
```

## Checkpoint C04-B — Output aggregation backward

For one row/group:

- derive the selected-probability gradient with shape `[G,M]`;
- derive the selected-V gradient with shape `[M,D]`;
- identify the contracted axis before choosing matrix order or transpose;
- verify that the selected-V result already includes the sum across G query
  heads sharing the KV group.

Do not continue to softmax until these two shapes and one numerical row are
understood.

## Checkpoint C04-C — Softmax and optional LSE backward

- backpropagate each `[G,M]` probability row to scores along only the selected
  key axis M;
- do not construct an explicit `[M,M]` Jacobian;
- include the optional LSE contribution only when `grad_lse` is supplied;
- preserve natural-log semantics;
- verify the one-token-support boundary:
  - output-only score gradient is zero;
  - an explicit LSE upstream gradient may make the score gradient nonzero.

## Checkpoint C04-D — Scaled score backward

- derive grouped Q gradient `[G,D]` from score gradient `[G,M]` and selected K
  `[M,D]`;
- derive selected-K gradient `[M,D]` and accumulate across G query heads;
- preserve the forward scale `1/sqrt(D)` in both paths;
- write grouped Q gradients back to contiguous model-facing Hq order.

## Checkpoint C04-E — Gather backward and original K/V gradients

- scatter-add selected-K and selected-V gradients to original token positions;
- accumulate contributions when different queries select the same original KV
  token;
- never overwrite an existing original-token gradient contribution;
- assert that positions absent from every effective support row have exact zero
  K/V gradients;
- return `AttentionGradients(dq, dk, dv)` with original layouts.

## Validation ladder

### Layer 1 — float64 manual backward versus autograd Oracle

Use the completed P1-C03 forward under a scalar loss with arbitrary upstream
`grad_output` and optional `grad_lse`. Compare manual `dQ/dK/dV` with PyTorch
autograd in float64.

### Layer 2 — float32 semantic Oracle

Compare manual gradients against autograd through P1-C02 masked-dense under the
same fixed selection and the same scalar upstream weights. This checks gathered
support, GQA grouping, and original K/V writeback semantics.

### Additional core probes

- Run the manual backward under `torch.inference_mode()` while guarding
  `torch.autograd.grad`, `torch.autograd.backward`, and `torch.Tensor.backward`.
- Check the one-token-support LSE path against its closed-form Q/K derivatives,
  independently of the autograd oracle.

### Layer 3 — optional low-precision transfer

After the core gate, compare CUDA FP16/BF16 behavior against float32. Require
finite values and controlled error. Do not treat this optional transfer check
as permission to optimize the Reference.

## Required core properties

- output-only and output-plus-LSE losses match float64 autograd;
- float32 gradients match the masked-dense semantic Oracle;
- GQA-shared K/V contributions accumulate correctly;
- different queries selecting the same original token accumulate correctly;
- support-external K/V gradients are exactly zero;
- one-token support has zero output-only Q/K gradients and nonzero V gradient;
- invalid upstream-gradient shape/dtype/device contracts raise clear `ValueError`s;
- B=2 and asymmetric KV-group support (including a partial final block and a future-only selected block) match both forward oracles;
- zero head dimension is rejected;
- one-token-support LSE gradients match an independent closed-form check;
- the implementation runs under `torch.inference_mode()` and does not call
  autograd internally.

## Commands

First diagnostic:

```bash
python -m pytest -q -s learning_debug/phase1/test_p1_c04_debug_cases.py
```

Chapter acceptance:

```bash
python -m pytest -q learning_tasks/phase1/test_p1_c04_numerics_gradients.py
```

Core gate:

```bash
python -m pytest -q learning_tasks/phase1/test_p1_c01_support.py
python -m pytest -q learning_tasks/phase1/test_p1_c02_masked_dense.py
python -m pytest -q learning_tasks/phase1/test_p1_c03_gathered.py
python -m pytest -q learning_tasks/phase1/test_p1_c04_numerics_gradients.py
python -m compileall -q src
python -m pytest -q
```

Optional transfer:

```bash
python -m pytest -q learning_transfer/phase1/test_p1_c04_low_precision_transfer.py
```


## Error-message convention

For rejected inputs, raise `ValueError` with concise English text that names the
violated semantic category and, where useful, the affected tensor or axis.
Acceptance and debugger checks match category keywords (for example
`duplicate`, `range`, `padding`, `empty`/`support`, `shape`/`4D`,
`dtype`/`type`, `device`, `batch`, `query`/`sequence`, `block`, or `head`/`GQA`). They do not require
one exact sentence. Keep the message diagnostic rather than tailoring it to one
specific regular expression.

## Hints

Request only one level at a time from:

```text
docs/learning/hints/P1_C04_HINTS.md
```
