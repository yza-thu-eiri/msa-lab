# Current Progress — Documentation Consolidation

This file records only the current maintenance task. Earlier session history is preserved in Git and formal course artifacts.

## 2026-09-14

### Phase A — baseline audit

- Baseline plan committed on `learn/phase2`.
- Created isolated branch `chore/docs-consolidation`.
- Confirmed the problem is control-plane duplication / hot-context inflation, not disk usage.
- Confirmed authoritative state to preserve: P2-C04 active, P2-C05 next, P2-C01/C02/C03 complete, forward half closed.

### Phase B — compact surviving control plane

Completed on cleanup branch:

- `AGENTS.md` reduced to repository hard rules, learner-owned edit boundaries, minimal startup, planning-memory override, frozen/maturity constraints.
- `CURRENT_STATE.md` reduced to live state, active task, frozen boundaries, current flow, minimal read order.
- `COACHING_PROTOCOL.md` became the single reusable teaching / architecture-to-code owner.
- `PHASE2_CODE_TASKS.md` reduced from curriculum encyclopedia to stable roadmap.
- `README.md` changed to stable human navigation with no mutable chapter snapshot.

Pending mechanical cleanup:

- `WORKSPACE_BOOTSTRAP.md` remote replacement rejected by connector; do not bypass safety checks.

### Phase C — policy consolidation

Completed:

- inlined transparent Reference validation budget into `src/msa_lab/reference/AGENTS.md`;
- merged learning-surface unlock / promotion rules into `CODE_OWNERSHIP_AND_REPLACEMENT_PLAN.md`.

### Phase E — bounded planning memory

Completed:

- reset `task_plan.md`;
- reset `findings.md`;
- reset `progress.md`;
- old planning history remains available through Git.

### Phase F — active task compression

Completed:

- compressed `P2_C04_ROUTING_KL_DESIGN_TASK.md`;
- generic design workflow now references `COACHING_PROTOCOL.md` instead of duplicating it;
- C04-specific theory contract, design questions, gradient probes and first-turn rule preserved.

## Remaining

1. delete only duplicated docs whose references are already safe;
2. leave bootstrap-dependent obsolete docs until bootstrap is patched locally;
3. remove temporary `DOCS_AUDIT_STATUS.md` before closeout;
4. run global stale-path/state audit;
5. verify no runtime/test/config/env changes;
6. merge cleanup branch back into `learn/phase2` after final review.
