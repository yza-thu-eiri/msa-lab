# Learning-surface Guardrails

The dense seed may contain infrastructure the learner has already practiced elsewhere:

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
| gathered sparse Main Reference | Phase 1 |
| MSA LSE/gradient properties | Phase 1 |
| Index Branch, Top-k, and local rule | Phase 2 |
| KL, detach, and warmup | Phase 2 |
| routing task and diagnostics | Phase 2 |
| Index BlockMax Triton | Phase 3 |
| group-reuse Main Triton | Phase 3 |
| Hybrid Autograd for MSA | Phase 3 |
| reverse metadata, worklists, slots, and combine | Phase 4 |
| manual fixed-support MSA backward | Phase 4 |

For every local exercise, the active task card must state:

- the learner-owned source file;
- read-only acceptance tests;
- current semantic boundary;
- completion commands;
- explicitly deferred production concerns.

Codex must follow `docs/learning/COACHING_PROTOCOL.md`: first attempt belongs to the learner, hints are progressive, and production mechanisms are introduced only one maturity level beyond the current accepted code.
