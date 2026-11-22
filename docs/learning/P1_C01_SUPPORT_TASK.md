# P1-C01 Code Exercise — Support Contract

## Boundary

Modify only:

```text
src/msa_lab/contracts/support.py
```

Treat as read-only:

```text
learning_tasks/phase1/test_p1_c01_support.py
```

Use `learning_debug/phase1/test_p1_c01_debug_cases.py` only as a debugger driver. Do not copy expected values from tests into the implementation.

## Goal

Implement two public functions:

```python
validate_fixed_block_ids(...)
block_ids_to_group_mask(...)
```

Input metadata:

```text
block_ids [B,N,Hkv,Ksel]
```

Output semantics:

```text
group_mask [B,N,Hkv,N] bool
```

Public interfaces:

```python
import torch

def validate_fixed_block_ids(
    block_ids: torch.Tensor, *, seq_len: int, block_size: int
) -> None: ...

def block_ids_to_group_mask(
    block_ids: torch.Tensor, *, seq_len: int, block_size: int
) -> torch.Tensor: ...
```

`group_mask[b,q,g,k]` is true exactly when key token `k` belongs to a selected block for `(b,q,g)` and is causally visible to query `q`.

## Before coding

For one row, write down:

1. the selected block IDs;
2. the token interval represented by each block;
3. the union of selected tokens after clipping the final partial block;
4. the causal intersection;
5. whether the final effective support is empty.

Example parameters for your own calculation:

```text
N=10, block_size=4, q=5, selected blocks=[1,2]
```

Do the calculation before opening the hint file.

## Checkpoint C01-A — Raw metadata contract

`validate_fixed_block_ids` must reject malformed metadata instead of silently repairing it.

Required invariants:

- rank-4 input;
- integer dtype;
- positive `seq_len` and `block_size`;
- query axis equals `seq_len`;
- only `-1` may be used as padding;
- padding is tail-only;
- valid IDs are in range;
- `Ksel` is positive; the selection axis cannot be empty;
- every row has at least one valid ID;
- valid IDs within one row are unique;
- valid ID order is not normalized.

Narrow command:

```bash
python -m pytest -q learning_tasks/phase1/test_p1_c01_support.py -k "reject_invalid_raw_metadata or reject_shape_mismatch"
```

Completion question: can you explain why validation must also be enforced by the public mask-building entry point, rather than only by callers that remember to call the validator?

## Checkpoint C01-B — Block IDs to selected token support

Turn each valid block ID into its token interval, clip intervals at `seq_len`, and form the mathematical union for every `[b,q,g]` row.

Required properties:

- output token axis has length `N`;
- final partial block is clipped;
- selected-block order does not change the result;
- GQA groups and batches remain independent;
- padding contributes no token;
- intermediate tensors follow the input device.

Recommended debugger case:

```bash
python -m pytest -q -s \
  learning_debug/phase1/test_p1_c01_debug_cases.py::test_debug_mixed_support_matrix
```

Observe, using your own variable names:

```text
raw block IDs
expanded or compared token positions
selected-token support
device of every temporary tensor
```

## Checkpoint C01-C — Causal support and empty rows

Intersect selected-token support with `k <= q` and reject any `[b,q,g]` row whose effective support is empty.

Required properties:

- a current block contributes only its causal prefix;
- a future-only block is a semantic no-op when useful support also exists;
- all-future selection is rejected at the exact offending row level;
- the public function enforces both raw and effective-support contracts.

Narrow command:

```bash
python -m pytest -q learning_tasks/phase1/test_p1_c01_support.py
```

## C01 gate

Core gate:

```bash
python -m pytest -q learning_tasks/phase1/test_p1_c01_support.py
python -m compileall -q src
python -m pytest -q
```

Optional next-maturity probes:

```bash
python -m pytest -q learning_transfer/phase1/test_p1_c01_transfer.py
```

Transfer failures do not invalidate the semantic gate. They identify the next robustness patch.

## What good looks like at this stage

A good P1-C01 Reference is:

- mathematically exact;
- explicit about validation and empty support;
- readable enough to inspect in a debugger;
- correct on CPU and deliberate about device placement;
- independent of future storage/gather order.

It does not need to be a production metadata kernel.

## Deferred production concerns

Record but do not implement yet:

- eliminating dense `[B,N,Hkv,N]` materialization;
- avoiding host synchronization in validation;
- canonical sorted metadata adapters;
- packed/CSR metadata;
- kernel work assignment and combine scheduling.


## Error-message convention

For rejected inputs, raise `ValueError` with concise English text that names the
violated semantic category and, where useful, the affected tensor or axis.
Acceptance and debugger checks match category keywords (for example
`duplicate`, `range`, `padding`, `empty`/`support`, `shape`/`4D`,
`dtype`/`type`, `device`, `batch`, `query`/`sequence`, `block`, or `head`/`GQA`). They do not require
one exact sentence. Keep the message diagnostic rather than tailoring it to one
specific regular expression.

## Hints

Do not open by default. When needed, request one level from:

```text
docs/learning/hints/P1_C01_HINTS.md
```
