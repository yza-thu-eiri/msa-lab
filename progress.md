# Current Progress — Documentation Consolidation

This file records only the current maintenance task. Earlier session history is preserved in Git and formal course artifacts.

## 2026-09-14

### Completed remotely on `chore/docs-consolidation`

- isolated cleanup branch created from `learn/phase2`;
- live-state duplication audited;
- `AGENTS.md` reduced to repository hard rules / edit permissions / startup / planning-memory override;
- `CURRENT_STATE.md` compressed to live state + active task + frozen boundaries + minimal read order;
- `COACHING_PROTOCOL.md` became the single reusable teaching and architecture-to-code owner;
- `PHASE2_CODE_TASKS.md` compressed from a large curriculum encyclopedia to a stable roadmap;
- `README.md` converted to stable navigation with no mutable chapter snapshot;
- `src/msa_lab/reference/AGENTS.md` now owns transparent Reference validation policy;
- `CODE_OWNERSHIP_AND_REPLACEMENT_PLAN.md` now owns learning-surface unlock/promotion rules;
- `P2_C02_SELECTION_DESIGN_TASK.md` updated to reference the new local validation owner;
- `P2_C04_ROUTING_KL_DESIGN_TASK.md` compressed to C04-specific theory/design/evidence;
- `CODE_DESIGN_REHEARSAL_PROTOCOL.md` removed after Coaching absorbed its unique rules;
- `task_plan.md`, `findings.md`, `progress.md` reset to bounded current-task memory;
- temporary `DOCS_AUDIT_STATUS.md` removed.

### Diff audit

`chore/docs-consolidation` was compared against `learn/phase2` after the main consolidation edits.

Observed result:

- cleanup branch ahead, target branch not ahead at that check;
- changed surfaces were documentation / AGENTS / planning only;
- no learner Python runtime, tests, config, lockfile, or environment files appeared in the diff.

### Connector-limited remainder

Remote replacement/deletion is still rejected for several legacy control-plane files. Repeated minimal attempts were intentionally stopped rather than bypassing the safety check.

Local mechanical cleanup required:

```text
WORKSPACE_BOOTSTRAP.md
CONTEXT_ROUTING.md
START_CODEX_SESSION.md
PATCH_GATE_P1_TO_P2-C01.md
REFERENCE_VALIDATION_POLICY.md
LEARNING_SURFACE_GUARDRAILS.md
TASK_REPORT_TEMPLATE.md   # only if confirmed unused
```

Required sequence:

1. patch bootstrap to the compact `AGENTS -> CURRENT_STATE -> COACHING -> active task` chain;
2. grep all candidate legacy paths;
3. update any real surviving references;
4. delete redundant legacy files whose unique content already has a surviving owner;
5. run stale-state/path grep + `git diff --check`;
6. compare cleanup branch against target again;
7. merge/fast-forward only after review.

Do not enter C04 implementation during this maintenance task.
