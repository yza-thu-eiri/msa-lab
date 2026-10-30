# P1-C03 Progressive Hints

Open only the requested level. Do not jump directly to a complete solution.

## H0 — Contract and observation

For one fixed `[b, query, hkv]` row, write down:

```text
support row
selected token indices
Q group shape
selected K/V shapes
score shape
output/LSE shapes
```

Use the debugger case before changing multiple parts of the function.

## H1 — Missing invariant

The gathered Reference must preserve the exact set represented by the C01 mask.
The token-index tensor therefore contains every and only `True` position from
one boolean support row. Raw block validation has already happened upstream;
C03 must not repair metadata.

## H2 — Shape guidance

A one-row support mask is `[N]`. The selected index result must be `[M]`, not
`[M,1]`. For one KV group:

```text
Q group    [G,D]
K selected [M,D]
V selected [M,D]
```

The selected score matrix keeps G and M and reduces D.

## H3 — Isolated PyTorch APIs

Useful APIs to investigate independently:

```python
torch.nonzero(row_mask, as_tuple=True)
tensor.index_select(dim, indices)
torch.logsumexp(scores, dim=-1)
```

Check the exact shapes each API returns before inserting it into the Reference.

## H4 — Local pseudocode structure

```text
validate inputs
build C01 group mask
group Q
allocate O/LSE
for b
  for query
    for hkv
      obtain one support row
      extract selected token indices
      gather K/V from that hkv group
      compute [G,M] scores
      compute probabilities/LSE/output
      write the G heads back
return AttentionOutput
```

Keep the first implementation transparent. Do not vectorize away the row-level
states needed for debugging.

## H5 — Complete solution boundary

A complete implementation may be provided only after the learner explicitly
requests it. Before doing so, preserve the public contract, C01 validation,
selected-only K/V access, model-facing head order, and ordinary autograd.
