# Phase 1 Attention References

## Completed semantic Oracle

```text
src/msa_lab/reference/masked_dense.py
```

P1-C02 materializes dense scores and excludes unsupported keys with a mask. It
is the completed semantic Oracle used to judge later selected-only paths.

## Completed gathered forward Reference

```text
src/msa_lab/reference/gathered_sparse.py
```

P1-C03 consumes the same C01 effective support but gathers and computes only the
selected-token K/V rows for each `[batch, query, KV-group]` row. Its transparent
Python-loop implementation is intentionally readable and diagnostic; it is not
a performance target or production GPU scheduler.

## Active manual backward scaffold

```text
src/msa_lab/reference/gathered_sparse_backward.py
```

P1-C04 manually differentiates the completed gathered forward under fixed
selection. The scaffold contains only the public interface, gradient result
contract, checkpoint descriptions, and `NotImplementedError`.

Active task card:

```text
docs/learning/P1_C04_NUMERICS_GRADIENTS_TASK.md
```

The learner must implement the backward without calling PyTorch autograd from
inside the Reference. Autograd through C03 and C02 is used only by read-only
tests as an Oracle.

Current C04 scope includes:

- grouped GQA gradient semantics;
- optional explicit LSE upstream gradients;
- selected K/V gradient computation;
- scatter-add to original K/V token positions;
- float64 and float32 correctness evidence;
- optional low-precision transfer checks.

Current C04 scope excludes custom `torch.autograd.Function`, vectorized/padded
execution, reverse metadata, Triton/CUDA kernels, and production scheduling.
