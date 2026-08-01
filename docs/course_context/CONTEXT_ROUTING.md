# Context Routing for Codex

## Goal

Give VS Code Codex enough context to coach the learner without flooding the session with future chapters, acceptance-test answers, stale branch state, or complete solutions.

## Branch routing comes first

```text
main
→ stable dense GQA baseline
→ no active Phase 1 checkpoint

learn/p1-c01-c02
→ P1-C01 learner implementation complete and locally verified
→ active P1-C02 masked-dense Oracle implementation
→ P1-C03 remains locked
```

Before using any branch-specific document:

```bash
git branch --show-current
```

On `learn/p1-c01-c02`, the result must match `CURRENT_STATE.md`. On `main`, do not use the learning branch's state or task cards. A mismatch is a hard stop; report it instead of switching branches automatically.

## Context layers

### Execution evidence

Highest priority after it is intentionally obtained:

- current source or diff;
- fresh terminal output;
- debugger observations;
- the relevant test assertion consulted for the current failure.

### Active learning contract

- `docs/course_context/CURRENT_STATE.md`;
- `docs/learning/COACHING_PROTOCOL.md`;
- `docs/learning/PHASE1_CODE_TASKS.md`;
- `docs/learning/P1_C02_MASKED_DENSE_TASK.md`.

### Upstream contract

For C02, `src/msa_lab/contracts/support.py` is the completed upstream semantic boundary. Read it to understand the exact group-mask output consumed by C02, but do not reopen or redesign C01 unless fresh evidence shows a regression.

### Optional support

- detailed C02 acceptance assertions after a first attempt or observed failure;
- C02 debugger cases and debug workflow;
- one requested C02 hint level;
- transfer checks after the C02 core gate;
- dense backend code for comparison, without copying its exact implementation path.

### Cold context

The paper, P1-C03+, future phases, kernel drafts, backward/combine materials, and full course archive remain outside routine context. Open them only when the current question requires them.

## Read order

### First C02 implementation attempt

```text
branch check
→ AGENTS.md
→ CURRENT_STATE.md
→ COACHING_PROTOCOL.md
→ PHASE1_CODE_TASKS.md
→ P1_C02_MASKED_DENSE_TASK.md
→ masked_dense.py scaffold
→ support.py upstream output contract
→ learner reasoning and first attempt
```

Do not read detailed acceptance assertions or hint files by default.

The entire C02 chapter is assigned, covering checkpoints A-E. Execute incrementally; do not truncate the chapter assignment to only raw scores.

### Review or debugging after an attempt

```text
branch check
→ current masked_dense.py or diff
→ observed failure or debugger state
→ only the relevant C02 assertion
→ optional diagnostic material
→ one requested hint level
```

## Intent routing

| User intent | Required context | Do not do automatically |
|---|---|---|
| Think before coding | C02 task card and source scaffold | read detailed assertions or provide implementation |
| First attempt | active checkpoint and `masked_dense.py` | use tests as an answer sheet |
| Syntax question | exact line and tiny API example | complete the function |
| Review attempt | current code, observed evidence, C02 contract | edit or expand every mapped issue |
| Debug failure | traceback, one relevant assertion, debugger workflow | redesign unrelated code |
| Authorized checkpoint work | active checkpoint and successive narrow tests | extend into another checkpoint without learner direction |
| Continue full C02 chapter | next A-E checkpoint after evidence | enter P1-C03 |
| Improve accepted code | acceptance evidence and transfer check | jump directly to kernel design |
| Complete module | gate evidence and deferred concerns | automatically start the next local module |

## Review policy

First give a compact ordered problem map. Expand only the first blocker. Keep later issues labeled but unexpanded unless the learner asks for a comprehensive audit.

## Authorization policy

One explicit authorization may cover the active checkpoint through multiple small patches. Report each patch and validation step. It does not cover another checkpoint, branch change, state edit, refactor, dependency change, commit, push, or merge.

The repository has already assigned the full C02 chapter, but learner-first editing authorization still applies checkpoint by checkpoint.

## Hint policy

```text
H0 contract and observation
H1 missing invariant
H2 shape and axis guidance
H3 isolated PyTorch API example
H4 pseudocode or local patch structure
H5 complete solution, only when explicitly requested
```

Hint files are not default context.

## Test lanes

```text
learning_debug/     debugger drivers; may fail during work
learning_tasks/     read-only chapter acceptance; inspect progressively
tests/              stable dense baseline
learning_transfer/  optional next-maturity checks
```

A transfer failure may remain deferred when the core gate passes. Record it; do not describe the module as production-ready.

## Production-learning order

```text
accepted semantic Reference
→ general production principle
→ evidence-backed MiniMax paper/public-code mapping
→ later implementation phase
```

## Gate and progress rule

A chapter core gate requires:

1. C02 acceptance passes;
2. compile, C01, and dense baseline tests pass;
3. the learner can explain the grouped shapes and key invariants;
4. transfer and production concerns are labeled.

Afterward, propose the exact state change and wait for learner confirmation.

## Webpage handoff

After the C02 gate is confirmed, stop automatic local progression and recommend returning to the webpage GPT. Summarize:

- what the masked-dense Oracle established;
- the next C03 gathered-reference theory;
- deferred transfer and production concerns;
- evidence required before the next local module.
