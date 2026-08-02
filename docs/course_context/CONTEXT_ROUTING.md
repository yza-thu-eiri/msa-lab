# Context Routing for Codex

## Goal

Give VS Code Codex enough context to coach the learner without flooding the session with future chapters, acceptance-test answers, stale branch state, or complete solutions.

## Branch routing comes first

```text
main
→ stable dense GQA baseline
→ no active Phase 1 checkpoint

learn/phase1
→ single cumulative Phase 1 learning line
→ C01, C02, and C03 are completed upstream evidence
→ P1-C03 gathered sparse Reference core gate is confirmed
→ P1-C04 local code remains locked pending webpage theory
```

Chapter progress is declared in `CURRENT_STATE.md`, not encoded in additional branch names. Legacy chapter-named branches are historical only and must not receive new work.

Before using any branch-specific document:

```bash
git branch --show-current
```

On `learn/phase1`, the result must match `CURRENT_STATE.md`. A mismatch is a hard stop; report it instead of switching branches automatically.

## Context layers

### Execution evidence

Highest priority after it is intentionally obtained:

- current `gathered_sparse.py` source or diff;
- fresh terminal output;
- debugger observations for one gathered row;
- the one acceptance assertion relevant to an observed failure.

### Active learning contract

- `docs/course_context/CURRENT_STATE.md`;
- `docs/learning/COACHING_PROTOCOL.md`;
- `docs/learning/PHASE1_CODE_TASKS.md`;
- `docs/learning/P1_C03_GATHERED_REFERENCE_TASK.md`.

These files currently record a completed C03 gate and webpage handoff rather than an active local implementation checkpoint.

### Upstream contracts

For C03:

- `src/msa_lab/contracts/support.py` defines valid raw metadata and exact effective support;
- `src/msa_lab/reference/masked_dense.py` is the completed semantic Oracle used for comparison;
- neither upstream file should be redesigned during C03 without fresh regression evidence and explicit authorization.

### Optional support

- the focused C03 debugger driver;
- one requested C03 hint level;
- detailed C03 assertions only after a first attempt or observed failure;
- C01/C02 tests when checking regressions.

### Cold context

P1-C04+, paper/kernel drafts, padded/vectorized surrogates, packed schedulers, backward/combine materials, and the full course archive remain outside routine context.

## Read order

### First C03 implementation attempt

```text
branch check
→ AGENTS.md
→ CURRENT_STATE.md
→ COACHING_PROTOCOL.md
→ PHASE1_CODE_TASKS.md
→ P1_C03_GATHERED_REFERENCE_TASK.md
→ gathered_sparse.py scaffold
→ support.py upstream contract
→ masked_dense.py comparison contract
→ learner reasoning and first attempt
```

Do not read C03 hint files or detailed acceptance assertions by default.

The entire C03 chapter is assigned, covering checkpoints A-E. Execute incrementally; do not truncate the chapter to only support extraction.

### Review or debugging after an attempt

```text
branch check
→ current gathered_sparse.py or diff
→ observed failure or debugger state
→ only the relevant C03 assertion
→ optional diagnostic driver
→ one requested hint level
```

## Intent routing

| User intent | Required context | Do not do automatically |
|---|---|---|
| Think before coding | C03 task card and scaffold | open hints or provide implementation |
| First attempt | active checkpoint and `gathered_sparse.py` | use tests as an answer sheet |
| Syntax/API question | exact line and tiny isolated API example | complete the row loop |
| Review attempt | current code, evidence, C03 contract | edit learner source without explicit authorization |
| Debug failure | traceback, one relevant assertion, debugger driver | redesign upstream C01/C02 |
| Continue full C03 chapter | next A-E checkpoint after evidence | enter P1-C04 |
| Complete module | C03 gate evidence and deferred concerns | automatically start C04 |

## Authorization policy

The hard source-edit rule in `AGENTS.md` applies. Review, diagnosis, test inspection, debugger configuration, and task routing do not authorize edits to learner-owned source.

Repository activation assigns the full C03 chapter, but source editing remains learner-first and requires explicit authorization when Codex would make the edit itself.

## Hint policy

```text
H0 contract and observation
H1 missing invariant
H2 shape and axis guidance
H3 isolated PyTorch API example
H4 pseudocode or local patch structure
H5 complete solution, only when explicitly requested
```

## Test lanes

```text
learning_debug/     one focused C03 breakpoint driver
learning_tasks/     read-only chapter acceptance
C01/C02 acceptance  completed upstream regression evidence
tests/              stable dense baseline
```

## Gate and progress rule

A C03 core gate requires:

1. C03 acceptance passes;
2. C01 and C02 acceptance remain green;
3. compile and dense baseline pass;
4. the learner can trace one row from effective support through indices, gathered K/V, selected scores, O, and LSE;
5. production concerns are labeled rather than implemented.

Afterward, propose the exact state change and wait for learner confirmation before editing progress files. Continue P1-C04 and later Phase 1 chapters on `learn/phase1`; do not create chapter-specific branches.

## Webpage handoff

The C03 gate is confirmed. Stop automatic local progression and return to the webpage GPT for P1-C04 numerics/gradient theory. Do not begin local P1-C04 code until the webpage handoff is complete and repository state is explicitly reactivated.
