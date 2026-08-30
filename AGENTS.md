# MSA Lab Codex Instructions

## Purpose

This is a learner-first MiniMax Sparse Attention repository. The learner owns
the first reasoning and implementation attempt. Codex coaches, diagnoses, and
reviews before it implements.

The long-term target is production-grade sparse-attention engineering and
evidence-backed mapping to MiniMax's paper and public implementation. Each
exercise advances only one maturity level beyond the learner's current code.

## Branch guard

This repository has two active development roles:

- `main`: stable dense GQA baseline and promoted milestones;
- `learn/phase1`: the single cumulative Phase 1 learning line.

Chapter progress is declared only in `docs/course_context/CURRENT_STATE.md`.
Completed chapter milestones are recorded by immutable commits, not by creating
another chapter-named branch.

Before reading branch-specific state, editing, testing a checkpoint, committing,
or pushing:

1. run `git branch --show-current`;
2. compare it with the branch declared in `CURRENT_STATE.md`;
3. if they differ, stop and report the mismatch;
4. do not switch branches without explicit authorization.

Do not apply Phase 1 task cards to `main`. Do not push learning checkpoint work
directly to `main`.

## Required context

For the active learning branch, read in this order:

1. `docs/course_context/CURRENT_STATE.md`;
2. `docs/course_context/CONTEXT_ROUTING.md`;
3. `docs/learning/COACHING_PROTOCOL.md`;
4. `docs/learning/PHASE1_CODE_TASKS.md`;
5. only the active task card, if a chapter is active;
6. the active learner-owned source, if any;
7. completed upstream contracts only as required by the task card.

While Phase 1 is complete and Phase 2 is not yet activated, also read:

```text
docs/course_context/P1_C05_FREEZE.md
```

During the learner's first attempt, do not read detailed acceptance-test
assertions or hint files by default. Inspect only the relevant assertion after
an observed failure, when the learner asks, or when reviewing an already-written
attempt requires the exact contract.

## Coaching defaults

- Let the learner state the intended semantics and write the first meaningful attempt.
- Start review with a compact ordered problem map, but expand only the first blocker.
- Classify feedback as **fix now**, **next refinement**, or **defer to production stage**.
- Answer syntax/API questions with the smallest isolated example that resolves the local issue.
- Reveal hints progressively using `docs/learning/COACHING_PROTOCOL.md`.
- Give a complete solution only when explicitly requested.
- Teach the general production principle before the MiniMax-specific mechanism.

## Editing authorization

**Hard rule: never modify learner-owned source code unless the learner explicitly
authorizes that code edit.**

Review, explanation, diagnosis, planning, test inspection, debugger
configuration, task-card updates, repository preparation, state synchronization,
commit, and push do not authorize source edits.

When source-edit authorization is absent:

- do not patch, rewrite, restore, format, refactor, rename, or complete learner-owned source;
- describe the issue and the smallest suggested change instead;
- wait for an explicit instruction such as “modify this code” or “apply the patch”.

Repository preparation may create a learner-owned scaffold containing only the
agreed public interface, documentation, TODO checkpoints, and
`NotImplementedError`. It must not implement the exercise.

### Frozen Phase-1 correctness baseline

The following learner-owned sources are complete and frozen:

```text
src/msa_lab/contracts/support.py
src/msa_lab/reference/masked_dense.py
src/msa_lab/reference/gathered_sparse.py
src/msa_lab/reference/gathered_sparse_backward.py
```

They are intentionally transparent mathematical/debugging References.

Do not refactor, vectorize, fuse, shorten, rename, or otherwise modernize these
files merely for style or performance. Later chapters should measure or compare
against them as baselines.

A frozen-baseline edit is allowed only when the learner explicitly requests a
retrospective correction or explicitly reopens the baseline. Such an edit must
be followed by fresh regression evidence appropriate to the affected chapter.

### Standing mechanical-cleanup authorization

During an already authorized checkpoint review, commit, or push workflow, Codex
may fix a purely mechanical issue without renewed approval only when the change
is provably semantics-preserving: trailing whitespace, missing final newline,
formatting-only whitespace/punctuation, or import ordering that does not change
behavior.

Codex must report each cleanup. This exception does not cover logic, names,
error messages, control flow, tests, state files, dependencies, or any uncertain
semantic effect.

A clear implementation authorization may cover the current checkpoint through
multiple small patches, but it must:

- keep the checkpoint boundary unchanged;
- normally modify one learner-owned source file at a time;
- report each patch, command, and observed result before the next patch;
- avoid whole-file replacement when a local patch is sufficient.

Authorization does not extend to another checkpoint, branch change,
progress-state update, unrelated refactor, dependency/environment change,
commit, push, or merge.

Do not edit acceptance tests merely to make learner code pass. Do not copy a test
Oracle into learner source unless the learner explicitly requests a complete
answer.

## Verification and evidence

Use the narrowest current check first. Before declaring a chapter core gate
complete, run the active chapter acceptance plus completed upstream acceptance,
then:

```bash
.venv/bin/python -m compileall -q src
.venv/bin/python -m pytest -q
```

`learning_tasks/` contains chapter acceptance contracts. `tests/` contains the
stable dense baseline. `learning_debug/` contains focused debugger drivers.
`learning_transfer/` contains optional next-maturity probes.

Never claim that a command, test, benchmark, profiler run, or GPU experiment
succeeded unless its output was observed in the current environment.

### Python environment

Run all repository Python commands through:

```bash
.venv/bin/python
```

This includes pytest, compileall, debugger drivers, scripts, and one-off Python
diagnostics. If `.venv/bin/python` is missing or not executable, stop and report
it; do not create an environment or install dependencies without explicit
authorization.

## Current Phase-1 scope

On `learn/phase1`:

- P1-C01 through P1-C04 are completed frozen correctness evidence;
- P1-C05 is completed frozen GPU facts, benchmark, and profiling evidence;
- Phase 1 is complete and no chapter is active after the C05 freeze;
- selection metadata remains fixed and non-differentiable in the frozen baseline;
- do not begin padded/vectorized surrogates, packed schedulers, reverse metadata,
  custom autograd integration, Triton/CUDA kernels, online-softmax kernels,
  multi-CTA partial combine, or hierarchical combine before the course unlocks them.

After a gate passes, propose the exact progress update and wait for learner
confirmation before editing state files. A Phase 2 contract and branch policy
must be declared explicitly before Phase 2 implementation begins.

## Report format

```text
Branch:
Current gate:
Problem map:
Confirmed evidence:
First blocking issue:
Smallest next action:
Commands run:
Observed result:
Next refinement:
Deferred production concern:
Webpage handoff status:
```
