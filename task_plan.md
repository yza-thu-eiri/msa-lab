# Current Task Plan

## Task

Consolidate the MSA course documentation control plane without changing runtime, tests, training semantics, or frozen Reference algorithms.

Authoritative detailed plan:

```text
docs/course_context/DOCUMENTATION_CONSOLIDATION_PLAN.md
```

This file is only the bounded execution index for the current complex task. Git history preserves previous planning sessions.

## Branch

```text
work branch: chore/docs-consolidation
target branch: learn/phase2
```

## Progress

- [x] Phase A — baseline / duplication audit
- [x] Phase B — compact surviving control plane: AGENTS, CURRENT_STATE, COACHING, Phase 2 roadmap, README
- [x] Phase C — merge reusable coaching / Reference validation / ownership-unlock rules into surviving owners
- [~] Phase D — duplicate-doc removal partially complete; remaining legacy control files require local mechanical cleanup because remote connector blocks them
- [x] Phase E — bound root planning memory
- [x] Phase F — compress active P2-C04 task
- [~] Phase G — diff surface checked; final stale-link/state grep still required after local mechanical cleanup
- [ ] Phase H — merge/closeout

## Completed remote consolidation

- `AGENTS.md` now owns repository hard rules only.
- `CURRENT_STATE.md` is the sole live-state owner.
- `COACHING_PROTOCOL.md` owns the architecture-to-code design rehearsal.
- `PHASE2_CODE_TASKS.md` is a stable roadmap rather than an active-state encyclopedia.
- `README.md` contains stable navigation only.
- `P2_C04_ROUTING_KL_DESIGN_TASK.md` keeps only C04-specific contract/design/evidence.
- `src/msa_lab/reference/AGENTS.md` owns transparent Reference validation budget.
- `CODE_OWNERSHIP_AND_REPLACEMENT_PLAN.md` owns learning-surface unlock/promotion rules.
- `CODE_DESIGN_REHEARSAL_PROTOCOL.md` removed.
- root planning memory reset to current task.
- temporary `DOCS_AUDIT_STATUS.md` removed.

## Remote connector limitation

The connector rejects replacement/deletion of some legacy control-plane documents. Do not bypass that safety check.

Local mechanical cleanup still needed for:

```text
docs/course_context/WORKSPACE_BOOTSTRAP.md
docs/course_context/CONTEXT_ROUTING.md
docs/course_context/START_CODEX_SESSION.md
docs/course_context/PATCH_GATE_P1_TO_P2-C01.md
docs/course_context/REFERENCE_VALIDATION_POLICY.md
docs/LEARNING_SURFACE_GUARDRAILS.md
docs/learning/TASK_REPORT_TEMPLATE.md   # delete only if grep confirms unused
```

The first file should be updated to the compact startup chain; the obsolete files should then be removed only after repository-wide reference cleanup.

## Hard boundaries

- no learner-owned Python runtime edits;
- no frozen Reference algorithm edits;
- no tests/config/environment/lockfile edits;
- no C04 semantic change;
- no automatic chapter advancement.

## Final validation required

After local cleanup:

1. grep deleted paths and stale live-state claims;
2. verify only `CURRENT_STATE.md` owns mutable chapter state;
3. verify default startup = `AGENTS -> CURRENT_STATE -> COACHING -> active task`;
4. run `git diff --check`;
5. verify changed files exclude Python runtime, tests, config, environment and lockfile;
6. compare `learn/phase2...chore/docs-consolidation`;
7. merge/fast-forward only after the target branch is still an ancestor or conflicts are reviewed.
