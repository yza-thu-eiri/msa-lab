# P1-C01 Progressive Hints

Open only the requested level. Stop before later levels.

## H0 — Contract restatement

The public output is a boolean set over key-token positions for every `(batch, query, KV group)`. It is not a list in selected-block storage order.

There are two independent rejection stages:

1. malformed raw metadata;
2. valid raw metadata whose causal intersection is empty.

## H1 — Conceptual decomposition

Separate the function into semantic stages:

```text
validate raw rows
→ represent key-token positions belonging to selected blocks
→ remove padding/out-of-range expansion artifacts
→ intersect with the causal relation
→ reduce only over the key axis to find empty rows
```

Name intermediates by meaning, not by the PyTorch operation used to create them.

## H2 — Shape guidance

Useful conceptual shapes:

```text
block_ids             [B,N,Hkv,Ksel]
block starts          [B,N,Hkv,Ksel]
within-block offsets  [Bk]
expanded token IDs    [B,N,Hkv,Ksel,Bk]
flattened candidates  [B,N,Hkv,Ksel*Bk]
query positions       [1,N,1,1]
effective mask        [B,N,Hkv,N]
```

For an empty-support check, preserve `[B,N,Hkv]` and reduce only the final token axis.

## H3 — PyTorch API guidance

Tiny isolated examples:

```python
x = torch.tensor([2, 5])
offsets = torch.arange(3, device=x.device)
candidates = x[:, None] + offsets
```

```python
rows_have_any = mask.any(dim=-1)
```

For indexed writes with repeated indices, a count tensor plus `scatter_add_` can represent set union after thresholding. A direct position comparison can also be a clear Reference approach.

## H4 — Patch structure

A local implementation structure can be:

```text
call validator
derive B/N/Hkv/Ksel and number of token candidates
create all temporaries on block_ids.device
build selected-token membership without allowing padding to write a true value
apply causal visibility
construct [B,N,Hkv,N] bool output
raise if any row has no true token
return output
```

Keep the exact operations learner-owned.

## H5 — Complete solution

A complete implementation is intentionally not stored in this hint file. Provide a complete solution only if the learner explicitly requests it; first inspect the learner's current attempt and preserve the smallest possible patch that satisfies the task contract.
