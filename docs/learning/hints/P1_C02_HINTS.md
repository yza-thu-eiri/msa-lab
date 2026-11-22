# P1-C02 Progressive Hints

Open only the requested level. Stop before later levels.

## H0 — Contract restatement

The Oracle computes dense query-key scores but masks them to C01 support. It returns one output vector and one natural-log LSE value for every query head.

## H1 — Conceptual decomposition

```text
validate inputs
→ expose KV group and within-group Q-head axes
→ compute scaled scores
→ align/broadcast C01 support
→ mask invalid keys
→ softmax, LSE, and P·V
→ restore model-facing head layout
```

## H2 — Shape guidance

One coherent internal layout is:

```text
Q grouped      [B,N,Hkv,G,D]
scores         [B,Hkv,G,Nq,Nk]
group support  [B,Nq,Hkv,Nk]
head support   [B,Hkv,1,Nq,Nk]
probabilities  [B,Hkv,G,Nq,Nk]
O grouped      [B,Hkv,G,Nq,D]
LSE grouped    [B,Hkv,G,Nq]
```

Other layouts can be correct if every axis is explicit and tests confirm the model-facing order.

## H3 — PyTorch API guidance

For an einsum, dimensions present in inputs but absent from the output are reduced. Dimensions present in the output are retained.

A small unrelated example:

```python
scores = torch.einsum("bqd,bkd->bqk", q, k)
```

To broadcast one support mask across a head-within-group axis, move existing axes into score order and insert a length-one axis at the group-head position.

`torch.softmax(..., dim=-1)` and `torch.logsumexp(..., dim=-1)` operate over keys when the key axis is last.

## H4 — Pseudocode structure

```text
validate q/k/v and metadata alignment
compute G
reshape Q to expose [Hkv,G]
scaled dot product → scores
C01 support → score-aligned boolean mask
fill invalid scores with -inf
probabilities and LSE over keys
probability-weighted V sum
permute grouped results to [B,N,Hkv,G,...]
reshape adjacent [Hkv,G] back to Hq
return AttentionOutput
```

## H5 — Complete solution

A complete implementation is intentionally not stored here. Provide a complete solution only if the learner explicitly requests it after sharing the current attempt and failing test. Preserve the learner's structure where possible and explain every changed axis.
