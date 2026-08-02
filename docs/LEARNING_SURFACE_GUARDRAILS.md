# Learning-surface Guardrails

The dense seed may contain infrastructure the learner has already practiced
elsewhere:

- dense training loop;
- metrics;
- checkpoint/resume;
- synthetic data;
- backend registry;
- dense causal GQA baseline.

MSA learning surfaces unlock only through their active task card:

| Learning surface | First phase |
|---|---|
| block/support semantics | Phase 1 |
| masked-dense semantic Oracle | Phase 1 |
| gathered sparse Main forward Reference | Phase 1 |
| LSE/gradient properties and transparent fixed-selection manual backward Reference | Phase 1 |
| Index Branch, Top-k, and local rule | Phase 2 |
| KL, detach, and warmup | Phase 2 |
| routing task and diagnostics | Phase 2 |
| Index BlockMax Triton | Phase 3 |
| group-reuse Main Triton | Phase 3 |
| Hybrid Autograd integration for MSA | Phase 3 |
| reverse metadata, worklists, slots, and combine | Phase 4 |
| production/fused sparse backward scheduling | Phase 4 |

The Phase-1 manual backward is deliberately a small Python-loop mathematical
Reference under fixed selection. It does not unlock custom autograd integration,
reverse metadata, fused kernels, or production scheduling.

For every local exercise, the active task card must state:

- the learner-owned source file;
- read-only acceptance tests;
- current semantic boundary;
- completion commands;
- explicitly deferred production concerns.

Codex must follow `docs/learning/COACHING_PROTOCOL.md`: the first attempt belongs
to the learner, hints are progressive, and production mechanisms are introduced
only one maturity level beyond the current accepted code.
