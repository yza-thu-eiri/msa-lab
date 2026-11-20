# Documentation Consolidation Plan

> **HISTORICAL / SUPERSEDED PLAN（2026-11-20 标记）**：这是 `learn/phase2` 时期的一次性 control-plane 整理计划，保留为治理决策来源，不是当前执行入口、动态状态或仍待逐项完成的 checklist。其单一 authority、冷存历史与不改 learner-owned runtime 的原则已进入 [AGENTS](../../AGENTS.md)、[CURRENT_STATE](CURRENT_STATE.md) 与 [COACHING_PROTOCOL](../learning/COACHING_PROTOCOL.md)；下文的 C04、文件处置和 commit 顺序只描述当时方案，不得覆盖当前正式树，也不因未勾选而认定当前工作未完成。

## Purpose

This plan controls the one-time consolidation of the MSA learning repository documentation on `learn/phase2`.

The problem is not disk usage. The problem is **control-plane duplication and hot-context inflation**:

- several files repeat the current chapter / phase state;
- some repeated state has already drifted and conflicts across files;
- learner/coaching rules are duplicated across `AGENTS.md`, learner profile, coaching protocol, phase transition docs, and the newly added design-rehearsal protocol;
- completed historical learning artifacts are still present in normal Codex read paths;
- `task_plan.md`, `findings.md`, and `progress.md` have become append-only session history rather than bounded current-task working memory;
- active task cards and phase boards sometimes restate the same theory and status in full.

The consolidation goal is therefore:

> Keep rich historical learning artifacts, but make the active course control plane small, single-source, current, and cheap to load.

This is a docs/control-plane refactor. It must not modify learner-owned runtime behavior, frozen References, tests, environment, or training semantics.

---

## 1. Target architecture

After consolidation, the normal Codex hot context should be approximately:

```text
AGENTS.md
-> docs/course_context/CURRENT_STATE.md
-> docs/learning/COACHING_PROTOCOL.md
-> active chapter task card
-> only the source / compact handoff explicitly required by that task
```

Everything else becomes either:

- stable human-facing navigation;
- phase roadmap;
- on-demand policy/reference;
- historical learning artifact;
- environment bootstrap;
- temporary current-task working memory.

### 1.1 Single-source ownership

The following ownership rules are authoritative after the refactor:

| Information | Single authoritative owner |
|---|---|
| current branch / phase / active chapter / checkpoint / next chapter | `docs/course_context/CURRENT_STATE.md` |
| repository-wide Codex hard rules, permissions, language, source-edit boundaries | `AGENTS.md` |
| general teaching method, learner-first behavior, architecture-to-code design process, review/hint/evidence workflow | `docs/learning/COACHING_PROTOCOL.md` |
| phase route and chapter-level questions / exits | `docs/learning/PHASE2_CODE_TASKS.md` |
| active chapter concrete execution contract | active chapter task card, currently `docs/learning/P2_C04_ROUTING_KL_DESIGN_TASK.md` |
| learner long-term profile/preferences | `docs/course_context/LEARNER_CURRICULUM_PROFILE.md` |
| completed phase technical handoff | `docs/course_context/PHASE*_SUMMARY.md` |
| learner-owned / seed / promotion ownership policy | `docs/course_context/CODE_OWNERSHIP_AND_REPLACEMENT_PLAN.md` |
| local Reference-specific validation/edit rules | `src/msa_lab/reference/AGENTS.md` |
| machine/environment reconstruction | `docs/course_context/WORKSPACE_BOOTSTRAP.md` |
| current complex maintenance task working memory | `task_plan.md`, `findings.md`, `progress.md`, bounded to current task only |
| historical truth | Git history / frozen phase branches / completed task cards |

No other document should independently restate mutable course state.

---

## 2. Non-negotiable invariants

During this consolidation:

1. Do not modify learner-owned runtime source under `src/` except local instruction files such as `AGENTS.md` when explicitly listed in this plan.
2. Do not modify frozen Phase 1 Reference algorithms or evidence.
3. Do not change C04 mathematical semantics, gradient ownership, chapter scope, or C05 boundary.
4. Do not delete unique learning evidence merely to reduce file count.
5. Prefer removing a document from the default read path before deleting it.
6. Delete a document only after its unique durable content has an identified surviving owner or is intentionally historical-only and recoverable from Git.
7. Dynamic state must end with exactly one owner: `CURRENT_STATE.md`.
8. The final default Codex startup path must not require old transition documents or completed chapter artifacts.
9. Every deletion/merge must be followed by repository search for stale path references.
10. Documentation changes must remain reviewable in small commits/checkpoints; avoid one giant opaque rewrite.

---

## 3. Known problems to eliminate

### 3.1 Dynamic-state duplication

Current mutable state is repeated in at least:

- `README.md`;
- `AGENTS.md` indirectly through startup rules;
- `docs/course_context/CURRENT_STATE.md`;
- `docs/course_context/CONTEXT_ROUTING.md`;
- `docs/course_context/START_CODEX_SESSION.md`;
- `docs/course_context/PATCH_GATE_P1_TO_P2-C01.md`;
- `docs/learning/PHASE2_CODE_TASKS.md`;
- root planning logs.

Observed drift already exists: some files still describe C01 or C04 as prepared/not active while `CURRENT_STATE.md` declares C04 active.

Target: only `CURRENT_STATE.md` owns current state. Other files may say “read CURRENT_STATE”, but must not copy the current value.

### 3.2 Teaching-rule duplication

Substantial overlap exists among:

- `AGENTS.md`;
- `LEARNER_CURRICULUM_PROFILE.md`;
- `COACHING_PROTOCOL.md`;
- `CODE_DESIGN_REHEARSAL_PROTOCOL.md`;
- `PATCH_GATE_P1_TO_P2-C01.md`;
- `LEARNING_SURFACE_GUARDRAILS.md`.

Target split:

```text
AGENTS.md                    = hard repository behavior / permissions / startup
COACHING_PROTOCOL.md         = reusable teaching + code-design process
LEARNER_CURRICULUM_PROFILE   = learner-specific observations/preferences, cold/on-demand
CODE_OWNERSHIP...            = ownership/promotion policy, cold/on-demand
PHASE2_CODE_TASKS            = phase roadmap only
```

### 3.3 Phase/task duplication

`PHASE2_CODE_TASKS.md`, chapter task cards, transition documents, and closure documents often repeat chapter theory, route, evidence, and current status.

Target:

```text
PHASE2_CODE_TASKS = compact roadmap
active task card  = concrete current execution contract
closure/bridge    = historical/on-demand recap
```

### 3.4 Planning-file accumulation

`task_plan.md`, `findings.md`, and `progress.md` currently retain many completed sessions and stale “current” states.

Target: these three files become bounded working memory for the **current complex maintenance task only**. Git preserves prior versions. Durable lessons must be promoted into formal docs before reset.

---

## 4. File-by-file intended disposition

### 4.1 Keep and simplify / update

#### `AGENTS.md`
Keep.

Role after consolidation:

- language requirement;
- branch/state check;
- hard learner-owned source edit authorization rule;
- frozen-source rule;
- minimal startup routing;
- explicit pointer to `COACHING_PROTOCOL.md` for teaching behavior;
- override for planning-with-files: root planning files are bounded current-task memory, not append-only permanent history.

Remove or avoid:

- copied current chapter values;
- detailed phase curriculum;
- detailed teaching workflow already owned by Coaching.

#### `docs/course_context/CURRENT_STATE.md`
Keep, but aggressively compress.

Target contents:

```text
branch
active phase/chapter
current checkpoint/status
completed immediate predecessors
prepared next chapter
active task card
frozen/reopen boundaries
minimal read pointers
small current data-flow map
```

Do not retain completed chapter narratives, old test-count histories, Foundation history, or long default read-order prose.

Target size: roughly 2–4 KB, not a strict line-count gate.

#### `docs/learning/COACHING_PROTOCOL.md`
Keep as the single general teaching/process owner.

Merge into it the unique useful ideas from `CODE_DESIGN_REHEARSAL_PROTOCOL.md`:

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

Explicitly state that the first four layers form the normal design gate for non-trivial learner-owned code.

Also absorb the durable “semantic freeze != permanent implementation freeze” principle.

Avoid repeating learner-specific retrospective anecdotes already owned by the profile.

#### `docs/learning/PHASE2_CODE_TASKS.md`
Keep, but convert from a 30+ KB curriculum encyclopedia into a compact phase roadmap.

Per chapter keep only:

- chapter question;
- what changes / what stays;
- major data-flow boundary;
- core exit/evidence;
- deferred next-phase concern.

Do not duplicate full active task-card implementation guidance.

Target size: roughly 4–8 KB.

#### `docs/learning/P2_C04_ROUTING_KL_DESIGN_TASK.md`
Keep as the current active task card, but compress after Coaching/roadmap ownership is settled.

Keep:

- C04 status and chapter question;
- frozen inputs;
- concise theory contract needed for code design;
- C04-specific design checkpoints;
- C04-specific gradient/evidence requirements;
- first-turn contract;
- exit/delivery to C05.

Remove:

- generic architecture-to-code rules now owned by Coaching;
- lengthy theory derivations already understood on webpage and summarized by contract;
- repeated Phase 2 route/state.

#### `README.md`
Keep as stable human-facing repository overview.

Remove mutable chapter status and exact “currently C01/C04” claims.

Keep:

- project purpose;
- branch roles;
- repository lanes;
- pointer to `CURRENT_STATE.md` for live state;
- workspace bootstrap link;
- learning-to-production ladder at a stable high level.

#### `docs/course_context/WORKSPACE_BOOTSTRAP.md`
Keep.

Remove copied live course-state values and stale `START_CODEX_SESSION.md` dependency.

Workspace reconstruction should end with “read `AGENTS.md` and `CURRENT_STATE.md`”, not a frozen chapter-specific prompt.

#### `docs/course_context/LEARNER_CURRICULUM_PROFILE.md`
Keep as cold/on-demand profile.

Do not heavily rewrite in the first pass unless required for duplicate ownership cleanup.

It must not be in the default startup chain.

#### `docs/course_context/CODE_OWNERSHIP_AND_REPLACEMENT_PLAN.md`
Keep as cold/on-demand ownership policy.

Absorb only unique durable learning-surface ownership statements if `LEARNING_SURFACE_GUARDRAILS.md` is removed.

Do not put current chapter status here.

#### `docs/course_context/PHASE1_SUMMARY.md`
Keep unchanged unless a stale cross-link must be corrected.

Role: compact Phase 1 technical handoff.

#### `PYTORCH_PHASE1_NOTES.md`, `PYTORCH_PHASE2_NOTES.md`, `PYTEST_DEBUG_WORKFLOW.md`
Keep. Read only when the active task actually needs them.

### 4.2 Remove from hot control plane, then decide delete vs historical keep

#### `docs/course_context/CONTEXT_ROUTING.md`
Current form is too large and duplicates state/roadmap/history.

Preferred outcome: eliminate it entirely if `AGENTS + CURRENT_STATE + active task` can fully replace its routing function.

Fallback: retain a tiny routing table only if a concrete unresolved consumer requires it.

No dynamic chapter value may remain there.

#### `docs/course_context/PATCH_GATE_P1_TO_P2-C01.md`
Historical transition contract. Its durable principles have already migrated into current profile/coaching/roadmap/state.

Preferred outcome: remove from active branch after verifying no unique required contract remains.

Git history / phase branch preserves the transition artifact.

#### `docs/course_context/START_CODEX_SESSION.md`
Delete after startup instructions are fully owned by `AGENTS.md + CURRENT_STATE.md`.

Reason: a chapter-specific startup prompt is guaranteed to become stale and already has.

#### `docs/LEARNING_SURFACE_GUARDRAILS.md`
Merge unique ownership/unlock rules into `CODE_OWNERSHIP_AND_REPLACEMENT_PLAN.md` and/or `AGENTS.md`, then delete if no unique content remains.

#### `docs/course_context/REFERENCE_VALIDATION_POLICY.md`
Merge durable local Reference validation policy into `src/msa_lab/reference/AGENTS.md`, then delete if no unique external consumer needs a standalone policy.

#### `docs/learning/CODE_DESIGN_REHEARSAL_PROTOCOL.md`
Merge unique rules into `COACHING_PROTOCOL.md`, update references, then delete.

#### `docs/learning/TASK_REPORT_TEMPLATE.md`
Check actual references/use.
If unused and fully covered by Coaching review/evidence guidance, delete.

### 4.3 Historical learning artifacts: keep but cold

Do not delete in the first consolidation pass:

- Phase 1 task cards;
- `PHASE1_CODE_TASKS.md`;
- Phase 1 freeze records;
- `PHASE1_LEARNING_RETROSPECTIVE.md`;
- Foundation task / reading guide / diff ledger;
- P2-C01/P2-C02 task cards;
- `P2_C03_CLOSURE_AND_C04_BRIDGE.md`.

They should simply disappear from the normal startup read path.

A later optional archive-directory reorganization can be considered only if it materially improves navigation and does not churn links unnecessarily.

---

## 5. Execution phases

### Phase A — Freeze baseline and map references

Goal: establish the exact pre-refactor documentation graph before deleting anything.

Actions:

1. record current branch/head;
2. list relevant docs/control files and sizes;
3. search repository references to candidate delete/merge files;
4. record all places that copy mutable chapter status;
5. record the current intended C04 state from `CURRENT_STATE.md` as the sole value to preserve;
6. do not edit runtime/test code.

Evidence:

- candidate file reference map;
- stale-state occurrence list;
- baseline commit SHA.

Exit: every planned deletion has known inbound references.

### Phase B — Establish compact control plane first

Goal: create the surviving owners before removing anything.

Order:

1. simplify/update `AGENTS.md`;
2. compress `CURRENT_STATE.md`;
3. merge design-rehearsal rules into `COACHING_PROTOCOL.md`;
4. simplify `PHASE2_CODE_TASKS.md`;
5. update README and workspace bootstrap to point at the new control plane.

Important: do not delete old routing/start/transition docs yet. They remain temporary fallback until the new control plane is internally complete.

Evidence:

- startup path can be explained using only surviving owners;
- current C04 state appears only in `CURRENT_STATE.md` among intended active control docs;
- no runtime diff.

### Phase C — Consolidate secondary policies

Goal: remove small standalone policy duplication.

Actions:

1. merge unique Reference validation rules into `src/msa_lab/reference/AGENTS.md`;
2. merge unique learning-surface ownership rules into `CODE_OWNERSHIP_AND_REPLACEMENT_PLAN.md` / root `AGENTS.md` as appropriate;
3. verify `TASK_REPORT_TEMPLATE.md` consumers and remove if redundant;
4. update all links before deletion.

Evidence:

- each deleted policy has a named surviving owner;
- repository search shows no stale references.

### Phase D — Remove obsolete control documents

Only after Phases B/C pass.

Candidate deletions:

- `docs/learning/CODE_DESIGN_REHEARSAL_PROTOCOL.md`;
- `docs/course_context/START_CODEX_SESSION.md`;
- `docs/course_context/PATCH_GATE_P1_TO_P2-C01.md`;
- `docs/course_context/CONTEXT_ROUTING.md` if fully replaced;
- `docs/LEARNING_SURFACE_GUARDRAILS.md` if fully merged;
- `docs/course_context/REFERENCE_VALIDATION_POLICY.md` if fully merged;
- `docs/learning/TASK_REPORT_TEMPLATE.md` if unused/redundant.

Do not delete historical chapter/phase learning artifacts in this phase.

Evidence:

- repository-wide path search clean;
- current C04 task still has all required dependencies;
- bootstrap/start path remains valid.

### Phase E — Bound the root planning memory

Goal: stop append-only session-history growth.

Actions:

1. add repository-level override in `AGENTS.md` for vendored `planning-with-files` behavior:
   - use root planning files only for the current complex task;
   - after durable findings are promoted into formal docs, reset/replace planning files for the next complex task;
   - Git history is the archive;
2. replace current `task_plan.md` with a concise pointer/status for this documentation-consolidation task, or make this consolidation plan the authoritative plan and keep `task_plan.md` as a short execution index;
3. reduce `findings.md` and `progress.md` to current-task findings/progress after ensuring durable historical material already exists elsewhere;
4. do not copy all historical session logs into another new archive file.

Evidence:

- no stale “Current Phase” from C01/C03/Foundation remains in current planning memory;
- current task can be resumed from the bounded files plus this plan.

### Phase F — Compress the active C04 task

Goal: make the active task card concrete and small without losing the theory contract.

Actions:

1. remove generic code-design workflow duplicated in Coaching;
2. retain concise C04 theory contract:
   - token-level student;
   - per-Q-head softmax then GQA probability mean teacher;
   - same effective support;
   - forward KL;
   - valid-row mean reduction;
   - teacher detach and Index-input detach;
   - selected-support blind spot / full-support interface boundary;
3. retain C04-specific design questions and evidence probes;
4. preserve “first local Codex turn = inspect/map, no implementation”.

Evidence:

- Codex can start C04 from `CURRENT_STATE + COACHING + C04 task` without C03 closure or Phase 2 transition docs;
- no C05 implementation details leak into the active task.

### Phase G — Global consistency audit

Run after all edits/deletions.

Checks:

1. search for deleted paths;
2. search for `active_chapter`, `prepared`, `P2-C01`, `P2-C03`, `P2-C04` in control docs and inspect whether occurrences are historical or stale mutable state;
3. verify only `CURRENT_STATE.md` claims the current chapter/state;
4. inspect all default read-order/startup instructions;
5. verify no active path requires Foundation or Phase 1 detailed docs by default;
6. verify Markdown links/paths where practical;
7. verify `git diff --check` locally if available, otherwise inspect changed-file diffs and ask local Codex for final mechanical validation;
8. ensure no unintended `src/*.py`, tests, config, environment, or lockfile changes.

Optional local Codex final verification prompt should be prepared after GitHub-side work is complete.

### Phase H — Closeout

Produce a concise final consolidation record containing:

- surviving hot-context files;
- deleted/merged files;
- new single-source ownership map;
- before/after approximate hot-context footprint;
- any deliberately retained duplication and why;
- exact final commit(s);
- local Codex verification instructions if still needed.

Do not create another large permanent “consolidation report” unless a real future consumer needs it; the plan plus Git history should be sufficient.

---

## 6. Commit strategy

Prefer several semantic commits rather than one giant rewrite:

```text
1. Add documentation consolidation plan
2. Consolidate active course control plane
3. Merge reusable coaching and local policy rules
4. Remove obsolete duplicated control docs
5. Reset bounded planning memory and compress C04 task
6. Fix links and finalize documentation consistency
```

Exact grouping may change if connector limitations require smaller writes, but each commit should have one understandable purpose.

Do not squash away the intermediate safety points during this task.

---

## 7. Decision rules during execution

When unsure whether to keep a file, apply these questions in order:

1. Does it contain unique durable information?
2. Is that information used during normal active work or only historical/on-demand review?
3. Is another surviving file already the correct semantic owner?
4. Would keeping this file force the same mutable fact to be maintained twice?
5. Can Git history preserve its value better than an active-branch control file?

Decision:

```text
unique + actively needed      -> keep in active control plane
unique + historical/on-demand -> keep cold
non-unique + useful rule      -> merge into correct owner
non-unique + stale control     -> delete after link cleanup
```

When unsure whether to copy content into another file, default to **reference, not duplication**.

---

## 8. Completion criteria

This consolidation is complete only when all are true:

- normal Codex startup requires no more than `AGENTS.md`, `CURRENT_STATE.md`, `COACHING_PROTOCOL.md`, and the active task before task-specific source/handoff reads;
- `CURRENT_STATE.md` is the sole owner of mutable course state;
- no surviving normal-read document contains stale C01/C03/C04 activation claims;
- generic architecture-to-code design guidance has one owner;
- current planning memory is bounded to the current task rather than multi-month append-only history;
- completed historical learning artifacts remain recoverable and are not accidentally promoted into the hot read path;
- C04 theory/code-design task remains complete enough to start local implementation design;
- no learner runtime, frozen Reference algorithm, tests, environment, or training semantics changed;
- repository reference search finds no stale links to deleted docs;
- the final structure can be explained in one compact ownership map.

---

## 9. Current execution status

```text
plan_created: yes
execution_started: no
current_phase: Phase A — Freeze baseline and map references
runtime_edits_allowed: no
historical_learning_artifact_deletion_allowed: no, unless separately justified later
```

Next action after this plan is accepted: execute **Phase A only**, record the reference/state map, then continue phase-by-phase against this file.
