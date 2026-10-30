# Phase 1 Support Contract

Active learner-owned implementation:

```text
src/msa_lab/contracts/support.py
```

Current responsibility:

```text
fixed block IDs [B,N,Hkv,Ksel]
→ validated raw metadata
→ effective causal token support [B,N,Hkv,N]
```

This package defines semantic support only. It does not define gather order, sorted canonical metadata, Top-k behavior, sparse kernel layout, or production scheduling.

Active task card:

```text
docs/learning/P1_C01_SUPPORT_TASK.md
```
