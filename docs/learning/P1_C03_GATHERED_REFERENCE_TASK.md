# P1-C03 Code Exercise — Gathered Sparse Main Reference

## Prerequisite

Begin only after the learner has confirmed the P1-C02 core gate on their current learning branch:

```bash
python -m pytest -q learning_tasks/phase1/test_p1_c02_masked_dense.py
python -m pytest -q learning_tasks/phase1/test_p1_c01_support.py
python -m compileall -q src
python -m pytest -q
```

Modify only:

```text
src/msa_lab/reference/gathered_sparse.py
```

Treat as read-only:

```text
learning_tasks/phase1/test_p1_c03_gathered.py
```

## Goal

Implement a transparent gathered Reference with this public interface:

```python
import torch
from msa_lab.backends.base import AttentionOutput

def gathered_sparse_gqa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_ids: torch.Tensor,
    *,
    block_size: int,
) -> AttentionOutput: ...
```

Expected layouts:

```text
Q       [B,N,Hq,D]
K, V    [B,N,Hkv,D]
O       [B,N,Hq,D]
LSE     [B,N,Hq]
G       = Hq / Hkv
```

The implementation must access only effective selected-token K/V rows for each
`[batch, query, KV-group]` row. It must not call `masked_dense_gqa` as its
implementation path. Review the actual function body for selected-index gather;
the NaN-poison test below is only a tripwire for common dense `0 * NaN` paths,
not proof that unsupported memory is never read.

## After theory teaching, before coding

After the tutor has taught the C03 concepts in the Start Card, explain these questions in your own words:

1. What does C03 verify that C02 does not?
2. Why must raw block metadata be validated before canonical token ordering?
3. Why can selected-token order change while O and LSE remain unchanged?
4. For one `[b,q,hkv]` row, what are the shapes of Q-group, selected K/V,
   selected scores, LSE, and output?
5. Why is a Python loop acceptable here but not a production kernel design?

## Checkpoint C03-A — Contract, support, and grouped Q

- validate Q/K/V rank, shape, floating dtype, common dtype/device, positive D,
  positive block size, and valid GQA divisibility;
- require `block_ids` to align with `[B,N,Hkv,Ksel]` and share the same device
  as Q/K/V;
- consume `block_ids_to_group_mask(...)` from C01;
- derive grouped Q `[B,N,Hkv,G,D]`;
- allocate output `[B,N,Hq,D]` and LSE `[B,N,Hq]` storage.

Do not duplicate or weaken the C01 raw-metadata contract.

## Checkpoint C03-B — Canonical effective indices and gather

For each `[b, query, hkv]` row:

- read the boolean effective-support row `[N]`;
- extract exactly the `True` token positions as a one-dimensional ascending
  index tensor `[M]`;
- gather K and V from the same KV group into `[M,D]`;
- do not sort, deduplicate, clip, or repair raw block IDs in C03;
- do not gather unsupported K/V rows.

Debugger observations:

```text
row mask [N]
selected indices [M]
gathered K [M,D]
gathered V [M,D]
```

## Checkpoint C03-C — Selected-token attention

For one row/group:

```text
Q group       [G,D]
K selected    [M,D]
V selected    [M,D]
scores        [G,M]
probabilities [G,M]
LSE           [G]
output        [G,D]
```

Requirements:

- reduce only over D when computing QK;
- scale by `1/sqrt(D)`;
- normalize and compute logsumexp along the selected-key axis;
- aggregate the same selected V ordering used by scores;
- one-token support must produce probability 1 and output equal to selected V.

## Checkpoint C03-D — Model-facing writeback

- map each KV group and within-group query head back to contiguous Hq order;
- write group output into `[B,N,Hq,D]`;
- write group LSE into `[B,N,Hq]`;
- preserve ordinary PyTorch autograd for both `output` and `lse`; do not detach
  or convert values to Python scalars during the computation.

## Checkpoint C03-E — Equivalence and properties

The chapter gate requires:

- gathered O/LSE match C02 masked-dense O/LSE for valid selections;
- all-visible selection matches dense causal GQA through the C02 Oracle;
- block-size-one behavior is correct;
- selection-order permutation is a semantic no-op;
- future-only selected blocks are a semantic no-op when support remains nonempty;
- perturbing unsupported K/V does not change O/LSE;
- unsupported K/V NaN poisoning does not contaminate O/LSE (a tripwire for common
  dense `0 * NaN` paths, not a formal proof of no unsupported memory access);
- `output` and `lse` each retain their required autograd paths;
- zero head dimension is rejected;
- one-token support returns its selected V and correct LSE;
- invalid metadata and incompatible input contracts raise errors.

## Commands

First diagnostic:

```bash
python -m pytest -q -s learning_debug/phase1/test_p1_c03_debug_cases.py
```

Chapter acceptance:

```bash
python -m pytest -q learning_tasks/phase1/test_p1_c03_gathered.py
```

Core gate:

```bash
python -m pytest -q learning_tasks/phase1/test_p1_c01_support.py
python -m pytest -q learning_tasks/phase1/test_p1_c02_masked_dense.py
python -m pytest -q learning_tasks/phase1/test_p1_c03_gathered.py
python -m compileall -q src
python -m pytest -q
```

## Deferred production concerns

Do not implement yet:

- padded/vectorized surrogate;
- packed/CSR metadata or length bucketing;
- block-tiled online softmax;
- multi-CTA partial O/LSE and combine;
- Triton/CUDA scheduling or benchmarks;
- custom backward or gradient equivalence work from P1-C04.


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
docs/learning/hints/P1_C03_HINTS.md
```
