# Seed v0.2 user-journey fixes

The seed now adds ordinary AI-project infrastructure without implementing MSA learning surfaces:

- evaluation and greedy generation;
- extensible metric extras for future routing metrics;
- extensible `TrainerState.extras` for warmup/sparse state;
- resume compatibility checks;
- run/environment manifest;
- per-layer attention backends and auxiliary-output plumbing;
- a deliberate note that the sparse backend signature will be refactored only after Phase 1 semantics;
- a dense overfit configuration.

This avoids broad rewrites during Phase 2 while preserving the learner-owned MSA contracts.
