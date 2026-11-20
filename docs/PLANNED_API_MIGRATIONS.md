# Planned API migrations

> **HISTORICAL SKETCH（2026-11-20 标记）**：本页记录早期接口迁移预想，不是当前 API 规范、激活顺序或实施清单。已经发生的接口以源码、对应 Chapter Handoff 和 Git 历史为证；未来能力范围以 [正式课程](learning/AI_INFRA_CURRICULUM.md) 为准，并在真实消费者出现时重新设计和验收。未勾验的旧设想不得表述为已完成。

The dense seed intentionally does not guess the sparse-selection metadata type.

Expected controlled migrations:

1. Gate P1: add semantic `RawSelection`, `SupportResult` and explicit Main References.
2. Early P2: add canonical padded `SelectionBatch` and refactor the Main backend once.
3. P2: add per-layer MSA auxiliary outputs and typed training mode state.
4. P3: register Index/Main GPU backends and Hybrid Autograd without changing the model trainer.
5. P5: add reverse metadata and the GPU backward/training backend behind integration interfaces.

2026-11-18: P4 now owns incremental inference and KV state; P6 runtime and P7 distributed/co-design. This migration sketch does not predefine future interfaces; see [canonical curriculum](learning/AI_INFRA_CURRICULUM.md).

Every migration requires differential tests against the prior Reference.
