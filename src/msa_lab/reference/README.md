# Phase 1 Attention References

## Completed semantic Oracle

```text
src/msa_lab/reference/masked_dense.py
```

P1-C02 materializes dense scores and excludes unsupported keys with a mask. It is the completed semantic Oracle used to judge later selected-only paths.

## Active gathered Reference

```text
src/msa_lab/reference/gathered_sparse.py
```

P1-C03 must consume the same C01 effective support but gather and compute only the selected-token K/V rows for each `[batch, query, KV-group]` row. The transparent Python-loop implementation is intentionally readable and diagnostic; it is not a performance target or production GPU scheduler.

Active task card:

```text
docs/learning/P1_C03_GATHERED_REFERENCE_TASK.md
```

The gathered implementation must not call `masked_dense_gqa` as its execution path. Equivalence is established through tests, not by delegating to the Oracle being compared.
