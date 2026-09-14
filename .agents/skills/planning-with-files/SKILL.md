---
name: planning-with-files
description: Implements Manus-style file-based planning for complex tasks. Creates task_plan.md, findings.md, and progress.md in the active planning workspace. Use when starting complex multi-step tasks, research projects, or any task requiring >5 tool calls.
---

# Planning with Files

Work like Manus: use persistent markdown files as working memory on disk.

## Planning workspace

Before creating files, determine the **planning workspace**.

Priority:

1. If the project/repository policy declares an active planning directory, use it.
2. Otherwise use an explicitly supplied planning directory.
3. If neither exists, fall back to the project root.

The three files always live together inside that workspace:

```text
<planning-workspace>/task_plan.md
<planning-workspace>/findings.md
<planning-workspace>/progress.md
```

A project may bind the workspace to a course/chapter, experiment, incident, or other durable work unit. Do not override a project-local workspace policy by recreating global root files.

## Quick Start

Before any complex task:

1. determine the planning workspace;
2. create `task_plan.md` using [templates/task_plan.md](templates/task_plan.md) as reference;
3. create `findings.md` using [templates/findings.md](templates/findings.md) as reference;
4. create `progress.md` using [templates/progress.md](templates/progress.md) as reference;
5. re-read the plan before major decisions;
6. update after each phase and after important discoveries/errors.

## The Core Pattern

```text
Context Window = RAM (volatile, limited)
Filesystem = Disk (persistent, durable)
```

Anything important to the current complex task should be recoverable from the planning workspace or another explicit persistent artifact.

## File Purposes

| File | Purpose | When to Update |
|---|---|---|
| `task_plan.md` | Goal, phases, current checkpoint, decisions | After each phase / major decision |
| `findings.md` | Discoveries, constraints, unresolved design facts | After important discoveries |
| `progress.md` | Actions taken, observed evidence, test results | Throughout execution |

## Critical Rules

### 1. Plan first

Do not begin a complex multi-step task without a plan. Use the project-declared workspace when one exists.

### 2. Persist before context gets stale

After several view/search operations or after inspecting rich material, write the durable findings needed for later decisions. The exact cadence is adaptive; avoid mechanical logging that adds no value.

### 3. Read before decide

Before a major decision or after a long gap, re-read the relevant plan/findings so the current goal and constraints are recent in the attention window.

### 4. Update after act

After a meaningful phase:

- update phase/checkpoint status;
- record important errors and their resolution;
- record files or state changed;
- separate observed evidence from expectation.

### 5. Log failures that affect future decisions

Record an error when it changes the plan, reveals a constraint, or could otherwise be repeated. Do not turn planning files into exhaustive command transcripts.

### 6. Never repeat an unchanged failed action

```text
if action_failed:
    diagnose
    mutate the next approach
```

## The 3-Strike Error Protocol

```text
ATTEMPT 1: diagnose and apply a targeted fix
ATTEMPT 2: use a genuinely different method/tool/assumption
ATTEMPT 3: rethink the broader design or plan
AFTER 3 comparable failures: surface the blocker clearly
```

Do not count mechanically different invocations of the same blocked action as different approaches.

## Read vs Write Guidance

| Situation | Action |
|---|---|
| Just wrote a planning file | Do not immediately reread unless verification is needed |
| Starting/resuming a complex phase | Read plan + relevant findings |
| Rich source produced a durable discovery | Write a concise finding |
| Error changes constraints | Record it in plan/findings/progress as appropriate |
| Current task becomes simple again | Stop expanding planning overhead |

## The 5-Question Reboot Test

A planning workspace should let a future session answer:

| Question | Primary source |
|---|---|
| Where am I? | current checkpoint in `task_plan.md` |
| Where am I going? | remaining phases |
| What's the goal? | goal statement |
| What have I learned? | `findings.md` |
| What have I done / observed? | `progress.md` |

## Lifecycle

The project decides the planning-workspace lifetime.

For a chapter-local/course-local policy, a completed chapter workspace may be frozen as a readable work trace while the next chapter creates a new workspace. Do not reuse an old workspace for a semantically different task merely to avoid creating files.

Git history provides version history; do not create a second large archive just to duplicate planning logs.

## When to Use This Pattern

Use for:

- multi-step tasks;
- research and audits;
- substantial code/design work;
- tasks spanning many tool calls or sessions;
- work where decisions/evidence must survive context compaction.

Skip for:

- simple questions;
- quick lookups;
- trivial single-file edits;
- tasks whose durable state already lives cleanly in another artifact.

## Templates

- [templates/task_plan.md](templates/task_plan.md)
- [templates/findings.md](templates/findings.md)
- [templates/progress.md](templates/progress.md)

## Scripts

Helpers accept an explicit planning location so project-local policies can be honored:

```bash
# args: project-name planning-directory
bash scripts/init-session.sh "P2-C04" "docs/course_context/courses/phase2/C04"

# explicit plan path
bash scripts/check-complete.sh "docs/course_context/courses/phase2/C04/task_plan.md"
```

`PLANNING_DIR` may also be used as an environment fallback by the scripts.

## Advanced Topics

- **Manus Principles:** [references/reference.md](references/reference.md)
- **Real Examples:** [references/examples.md](references/examples.md)

## Anti-Patterns

| Don't | Do Instead |
|---|---|
| Ignore a project-declared planning workspace | Use the declared workspace |
| Create root planning files when chapter-local files are active | Keep the three files with the active work unit |
| Treat planning files as an unlimited append-only chat log | Keep them useful for rebooting the current work unit |
| State goals once and forget them | Re-read the plan before major decisions |
| Hide meaningful failures and retry unchanged | Record and mutate the approach |
| Stuff all durable findings into context only | Persist concise findings |
| Create planning files inside the skill installation folder | Create them in the project planning workspace |
