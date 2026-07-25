# Planned API migrations

The dense seed intentionally does not guess the sparse-selection metadata type.

Expected controlled migrations:

1. Gate P1: add semantic `RawSelection`, `SupportResult` and explicit Main References.
2. Early P2: add canonical padded `SelectionBatch` and refactor the Main backend once.
3. P2: add per-layer MSA auxiliary outputs and typed training mode state.
4. P3: register Index/Main GPU backends and Hybrid Autograd without changing the model trainer.
5. P4: add reverse metadata and production analog behind integration interfaces.

Every migration requires differential tests against the prior Reference.
