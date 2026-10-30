# Hybrid Training contract draft

This is a design contract, not an implementation in seed v0.1.

## Warmup mode

```text
PyTorch dense Main
+ PyTorch full-support Index/KL
+ ordinary autograd
```

The GPU sparse kernels do not control visibility during warmup.

## Sparse mode forward

```text
Qidx/Kidx
→ fused GPU Index Score + causal BlockMax
→ Top-k + current local block
→ group-fused GPU Main forward
→ O/LSE
```

## Sparse mode KL reconstruction

Block max is insufficient for token-level KL. The training path must additionally:

```text
selected blocks
→ gather selected Index K tokens
→ recompute selected token-level Index logits
→ gather/recompute selected Main logits
→ use Main LSE to recover per-head probabilities
→ average probabilities within each GQA group
→ selected-support KL
```

## Sparse mode backward

Initial bridge:

```text
GPU forward outputs
→ PyTorch selected-token recomputation
→ ordinary/manual autograd gradients
```

Phase 4 replaces the opaque part with a manual PyTorch fixed-support backward Reference.

## Saved state

- selected indices and valid counts;
- Q/K/V or recomputation inputs;
- O/LSE;
- model training mode;
- warmup/sparse state;
- checkpoint step/tokens/RNG/data cursor.

## Required equivalence

- Reference forward vs Hybrid forward;
- Reference gradients vs Hybrid gradients;
- Reference training state vs Hybrid state;
- warmup path unchanged;
- fallback when kernels do not support a configuration.
