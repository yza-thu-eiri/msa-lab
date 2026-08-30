# PyTorch Phase 2 Learning Notes

## Purpose

This is a living API/implementation notebook for Phase 2. It is not a prewritten tutorial and should not be filled speculatively.

Add an entry only when an API or implementation pattern is actually learned, reused, or blocks progress.

Each useful entry should answer:

```text
What problem does this operation solve?
What are the important input/output shapes?
What is the smallest syntax worth remembering?
Where does it appear in the MSA pipeline?
What common mistake should be avoided?
```

Prefer short, learner-written explanations over exhaustive API documentation.

## Carry directly from Phase 1

Normally reuse without re-teaching:

- `reshape`;
- `softmax(dim=-1)`;
- `repeat_interleave`;
- `expand`;
- `clone`;
- CUDA Event timing basics.

Brief reminder on first reuse when useful:

- `flatten`;
- `None` / `unsqueeze` / broadcasting;
- `logsumexp`.

Use a small isolated example when needed:

- nontrivial `matmul` / `@` / `transpose` combinations;
- `torch.where(condition)[0]`;
- `torch.arange` with deliberate device/dtype handling.

Do not assume fluency yet for:

- `einsum`;
- functional `torch.gather`;
- autograd/gradient-inspection APIs beyond what has been explicitly used;
- optimizer/checkpoint/RNG state APIs;
- new training or routing utilities introduced in Phase 2.

## Phase 2 entries

Add entries here incrementally during P2-C01 and later chapters. Do not pre-fill future APIs simply because they may be used later.
