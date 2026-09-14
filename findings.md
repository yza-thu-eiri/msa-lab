# Current Findings — Documentation Consolidation

This file stores only findings needed for the current documentation-consolidation task. Older findings remain available in Git history and formal course artifacts.

## Confirmed structure problems

- Mutable course state was duplicated across README, CURRENT_STATE, CONTEXT_ROUTING, START_CODEX_SESSION, transition docs, Phase 2 board, and planning logs.
- That duplication already drifted: some documents described old C01/C04 activation states while CURRENT_STATE had moved on.
- General teaching rules were duplicated across root AGENTS, COACHING_PROTOCOL, learner profile, transition docs, guardrails, and the separate code-design protocol.
- `task_plan.md`, `findings.md`, and `progress.md` had become append-only multi-month history rather than bounded working memory.

## New ownership model

```text
AGENTS.md
  repository hard rules / permissions / startup

CURRENT_STATE.md
  only mutable course-state owner

COACHING_PROTOCOL.md
  only reusable teaching + architecture-to-code process owner

PHASE2_CODE_TASKS.md
  stable phase roadmap

active task card
  chapter-specific execution contract
```

Cold/on-demand: learner profile, ownership plan, phase summaries, completed chapter cards, Foundation docs, API/debug notes.

## Durable design rule

For non-trivial learner-owned code:

```text
system goal
-> module architecture
-> data/state flow
-> interface boundaries
-> semantic algorithm decomposition
-> local implementation
-> integration
-> evidence
```

The first four layers are the normal design gate.

Also:

```text
semantic freeze != permanent implementation freeze
```

Transparent References may intentionally remain loop-heavy or redundant correctness Oracles; mature execution should normally be a separate path proven equivalent.

## Policy consolidation

- Reference validation policy now belongs in `src/msa_lab/reference/AGENTS.md`.
- Learning-surface phase unlock / promotion policy now belongs in `CODE_OWNERSHIP_AND_REPLACEMENT_PLAN.md`.
- Generic code-design rehearsal now belongs in `COACHING_PROTOCOL.md`.

## Connector limitation

Remote writes work on `chore/docs-consolidation`, but replacement of `WORKSPACE_BOOTSTRAP.md` is still rejected by the connector. Do not bypass the safety check. Keep bootstrap-referenced obsolete docs until a local mechanical patch updates that file.

## Current C04 state to preserve

```text
P2-C04 active
P2-C05 next
P2-C01/C02/C03 complete
FORWARD HALF CLOSED
```

C04 theory/code-design semantics are unchanged by this documentation refactor.
