# P1-C04 Progressive Hints

Open only the requested level. Do not jump directly to a complete implementation.

## H0 — Dependency and shape map

For one `[b, query, hkv]` row, write down:

```text
Q group       [G,D]
selected K/V  [M,D]
scores/P      [G,M]
O / grad O    [G,D]
LSE / grad LSE [G]
```

For the gradient currently being derived, state:

1. the exact target element;
2. every output element it influences;
3. the axis whose paths must be summed;
4. the target gradient shape.

## H1 — Output-layer invariant

The selected probability tensor keeps one row per query head. The selected V
gradient does not keep the query-head axis because V is shared within a KV
group. One of the two output-layer gradients contracts D; the other contracts G.

Do not choose a transpose until the contracted and retained axes are explicit.

## H2 — Softmax row invariant

One score position affects every probability position in the same selected-key
row, but no probability in another `[b,query,hkv,g]` row. Compute one row scalar
from probability and its upstream gradient, then broadcast that scalar back
across M. An explicit M-by-M Jacobian is unnecessary.

The optional LSE upstream gradient is one scalar per row and broadcasts across M.

## H3 — Score and gather guidance

For score backward:

```text
score grad  [G,M]
Q group     [G,D]
selected K  [M,D]
```

One result keeps `[G,D]`; the other keeps `[M,D]`. Arrange the matrix product so
the axis to be summed is in the two inner positions.

For gather backward, use the selected index tensor to add each `[M,D]` row into
its original token position. Zero-initialize original K/V gradient storage and
add; do not assign.

## H4 — Local implementation structure

```text
validate public and upstream-gradient contracts
build C01 effective support
group Q and grad_output
zero dQ/dK/dV
for b
  for query
    for hkv
      recover selected indices
      gather K/V and replay selected forward state
      derive dP and selected dV
      derive dS, including optional LSE path
      derive grouped dQ and selected dK
      write grouped dQ
      scatter-add selected dK/dV into original positions
return AttentionGradients
```

Implement and validate one checkpoint at a time. Do not vectorize the row loop.

## H5 — Complete solution boundary

A complete backward implementation may be provided only after the learner
explicitly requests that answer. Preserve C01 metadata semantics, grouped GQA
sharing, natural-log LSE, selected-only access, and original-token scatter-add.
