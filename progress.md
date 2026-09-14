# Progress — Documentation Consolidation

## Status

```text
branch: chore/docs-consolidation
baseline: learn/phase2
backup: backup/phase2-before-docs-consolidation-20260914
phase: final audit
runtime changes: none expected
```

## Completed

- active control plane split into single owners;
- `AGENTS.md` reduced to repository hard rules;
- `CURRENT_STATE.md` reduced to live state only;
- architecture-to-code design rehearsal merged into `COACHING_PROTOCOL.md`;
- `PHASE2_CODE_TASKS.md` reduced to roadmap;
- C04 task compressed to C04-specific theory/design/evidence;
- root planning files reset to bounded current-task memory;
- Reference validation rules moved into `src/msa_lab/reference/AGENTS.md`;
- learning-surface/promotion rules moved into `CODE_OWNERSHIP_AND_REPLACEMENT_PLAN.md`;
- `CODE_DESIGN_REHEARSAL_PROTOCOL.md` removed;
- temporary audit status file removed;
- README no longer depends on legacy bootstrap/startup/routing documents.

## Deliberately retained as cold history

Some legacy control/transition documents remain physically present because remote safety checks reject rewriting/deleting them. They are no longer referenced by the normal startup path. Keeping them cold also improves recoverability.

Examples include old bootstrap/routing/startup/transition policy artifacts. They are not authoritative owners.

## Final checks

Before fast-forwarding `learn/phase2`:

1. compare `learn/phase2...chore/docs-consolidation`;
2. confirm cleanup branch is ahead and not behind;
3. confirm no runtime/test/config/lockfile changes;
4. preserve `backup/phase2-before-docs-consolidation-20260914`;
5. fast-forward only after the checks above pass.
