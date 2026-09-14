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
- [x] Phase B — compact surviving control plane, except `WORKSPACE_BOOTSTRAP.md` mechanical patch blocked by connector
- [x] Phase C — merge reusable coaching / Reference validation / ownership-unlock rules into surviving owners
- [ ] Phase D — remove obsolete duplicated control docs after final reference cleanup
- [x] Phase E — bound root planning memory
- [x] Phase F — compress active P2-C04 task
- [ ] Phase G — global consistency / stale-link / changed-surface audit
- [ ] Phase H — merge/closeout

## Current blockers

`docs/course_context/WORKSPACE_BOOTSTRAP.md` replacement is being rejected by the remote connector. Do not bypass that safety check. Keep old control docs referenced by bootstrap until a local mechanical patch removes those links.

## Hard boundaries

- no learner-owned Python runtime edits;
- no frozen Reference algorithm edits;
- no tests/config/environment/lockfile edits;
- no C04 semantic change;
- no automatic chapter advancement.

## Next action

Finish deletions that are already reference-safe, then run the global audit. Prepare a small local Codex patch only for any connector-blocked mechanical cleanup, verify it, and merge the cleanup branch back into `learn/phase2` only after the target branch is confirmed unchanged or conflicts are reviewed.
