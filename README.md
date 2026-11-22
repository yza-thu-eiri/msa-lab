# MSA-Lab · Phase 1 Starter

This branch, `starter/phase1`, is the clean learner-facing starting point for Phase 1 of the MSA-Lab course.

It combines the verified dense causal GQA training seed with four intentionally unimplemented learning surfaces:

1. P1-C01 — fixed block metadata and effective causal support;
2. P1-C02 — masked-dense GQA semantic Oracle;
3. P1-C03 — gathered sparse GQA Reference;
4. P1-C04 — numerics and manual fixed-selection gradients.

The four learning modules are **skeletons**, not working implementations. Their `NotImplementedError` is intentional. The acceptance tests are the chapter contracts that the learner will satisfy incrementally.

## Start here

Read [START_HERE.md](START_HERE.md) before installing or editing anything. If using a project-aware AI tutor, configure it with [Project Instructions](docs/course_context/PROJECT_INSTRUCTIONS.md); those instructions point back to the repository contracts and do not replace them.

The recommended workflow is:

- clone this distribution branch;
- create a separate learner-owned branch;
- install the CPU environment using [ENVIRONMENT.md](docs/learning/ENVIRONMENT.md);
- run the dense seed baseline;
- begin with the P1-C01 Start Card.

## Test lanes

- `tests/`: stable dense-seed baseline;
- `learning_tasks/phase1/`: read-only chapter acceptance contracts;
- `learning_debug/phase1/`: debugger drivers; they may fail while a chapter is incomplete;
- `learning_transfer/phase1/`: optional robustness and low-precision transfer checks, not core Gate requirements.

Pytest is configured to discover only `tests/` by default. Run chapter suites explicitly as described in [P1_START_HERE.md](docs/learning/P1_START_HERE.md).

## Scope

Starter v1 contains P1-C01 through P1-C04 only. It does not include later phases, GPU kernel implementations, author-specific learning history, or completed Reference implementations.
