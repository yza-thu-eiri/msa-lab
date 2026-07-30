# Context Routing for Codex

## Goal

Give VS Code Codex enough context to coach the learner without flooding the session with future chapters, acceptance-test answers, stale branch state, or complete solutions.

## Branch routing comes first

```text
main
→ stable dense GQA baseline
→ no active Phase 1 checkpoint

learn/p1-c01-c02
→ active P1-C01 learning
→ P1-C02 prepared but blocked by C01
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
- the active task card.

### Optional support

- detailed acceptance assertions after a first attempt or observed failure;
- debug workflow and diagnostic cases;
- one requested hint level;
- transfer checks after the core gate;
- dense backend code for comparison.

### Cold context

The paper, future phases, kernel drafts, backward/combine materials, and full course archive remain outside routine context. Open them only when the current question requires them.

## Read order

### First implementation attempt

```text
branch check
→ AGENTS.md
→ CURRENT_STATE.md
→ COACHING_PROTOCOL.md
→ PHASE1_CODE_TASKS.md
→ active task card
→ target source or skeleton
→ learner reasoning and first attempt
```

Do not read detailed acceptance assertions or hint files by default.

### Review or debugging after an attempt

```text
branch check
→ current source or diff
→ observed failure or debugger state
→ only the relevant assertion
→ optional diagnostic material
→ one requested hint level
```

## Intent routing

| User intent | Required context | Do not do automatically |
|---|---|---|
| Think before coding | task card and source skeleton | read detailed assertions or provide implementation |
| First attempt | task card and target source | use tests as an answer sheet |
| Syntax question | exact line and tiny API example | complete the function |
| Review attempt | current code, observed evidence, contract | edit or expand every mapped issue |
| Debug failure | traceback, one relevant assertion, debugger workflow | redesign unrelated code |
| Authorized checkpoint work | active checkpoint and successive narrow tests | extend into another checkpoint |
| Improve accepted code | acceptance evidence and transfer check | jump directly to kernel design |
| Complete module | gate evidence and deferred concerns | automatically start the next local module |

## Review policy

First give a compact ordered problem map. Expand only the first blocker. Keep later issues labeled but unexpanded unless the learner asks for a comprehensive audit.

## Authorization policy

One explicit authorization may cover the active checkpoint through multiple small patches. Report each patch and validation step. It does not cover another checkpoint, branch change, state edit, refactor, dependency change, commit, push, or merge.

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

1. chapter acceptance passes;
2. compile and dense baseline pass;
3. the learner can explain the central shape and invariant;
4. transfer and production concerns are labeled.

Afterward, propose the exact state change and wait for learner confirmation.

## Webpage handoff

After a module or chapter gate is confirmed, stop automatic local progression and recommend returning to the webpage GPT. Summarize:

- what the code exercise established;
- the next theory or paper mechanism;
- deferred transfer and production concerns;
- evidence required before the next local module.
