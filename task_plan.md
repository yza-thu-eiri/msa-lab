# Current Task Plan

## Task

Consolidate the MSA course documentation control plane without changing runtime, tests, training semantics, or frozen Reference algorithms.

Detailed one-time plan:

```text
docs/course_context/DOCUMENTATION_CONSOLIDATION_PLAN.md
```

This file is only the bounded execution index for the current complex task. Git history preserves previous planning sessions.

## Branches

```text
work branch:   chore/docs-consolidation
target branch: learn/phase2
backup branch: backup/phase2-before-docs-consolidation-20260914
```

## Completion status

- [x] Phase A — baseline / duplication audit
- [x] Phase B — compact surviving control plane
- [x] Phase C — merge reusable coaching / Reference validation / ownership-unlock rules into surviving owners
- [x] Phase D — duplicate hot-path docs removed or demoted to cold historical artifacts
- [x] Phase E — bound root planning memory
- [x] Phase F — compress active P2-C04 task
- [x] Phase G — global changed-surface / state-owner audit
- [~] Phase H — cleanup branch complete; merge to `learn/phase2` remains

## Final active control plane

```text
AGENTS.md
-> docs/course_context/CURRENT_STATE.md
-> docs/learning/COACHING_PROTOCOL.md
-> active task card named by CURRENT_STATE
-> only source / compact handoff / API notes explicitly required by that task
```

Ownership:

```text
live course state:
  docs/course_context/CURRENT_STATE.md

repository hard rules / permissions / startup:
  AGENTS.md

general teaching + architecture-to-code design:
  docs/learning/COACHING_PROTOCOL.md

Phase 2 route:
  docs/learning/PHASE2_CODE_TASKS.md

current chapter execution contract:
  docs/learning/P2_C04_ROUTING_KL_DESIGN_TASK.md

Reference validation:
  src/msa_lab/reference/AGENTS.md

learning-surface / promotion policy:
  docs/course_context/CODE_OWNERSHIP_AND_REPLACEMENT_PLAN.md
```

## Historical / cold docs

Some older bootstrap/routing/startup/transition policy files remain physically present because the remote connector rejects rewriting/deleting them. They are no longer part of normal navigation and are not authoritative owners.

This is intentional: hot-context reduction is complete without destroying recoverability. Git history plus the backup branch retain all pre-cleanup content.

## Safety audit

`chore/docs-consolidation` is a linear descendant of `learn/phase2` and the final compare showed:

```text
ahead: 19
behind: 0
```

Changed surface contains only Markdown / AGENTS / planning files. No Python runtime, tests, configs, environment files, `pyproject.toml`, or `uv.lock` were changed. The only `src/` change is `src/msa_lab/reference/AGENTS.md`, which is an instruction document.

## Remaining action

Merge `chore/docs-consolidation` into `learn/phase2` through the prepared PR. Do not begin C04 implementation as part of this maintenance task.
