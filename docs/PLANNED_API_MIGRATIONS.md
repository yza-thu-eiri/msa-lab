# Planned API migrations

The dense seed intentionally does not guess the sparse-selection metadata type.

Expected controlled migrations:

1. Gate P1: add semantic `RawSelection`, `SupportResult` and explicit Main References.
2. Early P2: add canonical padded `SelectionBatch` and refactor the Main backend once.
3. P2: add per-layer MSA auxiliary outputs and typed training mode state.
4. P3: register Index/Main GPU backends and Hybrid Autograd without changing the model trainer.
5. P5: add reverse metadata and the GPU backward/training backend behind integration interfaces.

2026-11-18: P4 now owns incremental inference and KV state; P6 runtime and P7 distributed/co-design. This migration sketch does not predefine future interfaces; see [canonical curriculum](learning/AI_INFRA_CURRICULUM.md).

Every migration requires differential tests against the prior Reference.
