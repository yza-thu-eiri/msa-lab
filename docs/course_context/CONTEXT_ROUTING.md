# Context Routing for Codex

## Goal

Give VS Code Codex enough durable context to coach the learner well without flooding the session with future chapters or complete solutions.

## Authoritative layers

### Execution evidence

Highest priority:

- current source code;
- current tests;
- fresh terminal output;
- debugger observations.

### Active learning contract

- `docs/course_context/CURRENT_STATE.md`
- `docs/learning/COACHING_PROTOCOL.md`
- `docs/learning/PHASE1_CODE_TASKS.md`
- the current task card

### Optional support

- debug workflow and diagnostic cases;
- one requested hint level;
- transfer checks after the core gate;
- dense backend code for comparison.

### Cold context

The paper, future phases, kernel drafts, backward/combine materials, and full course archive remain outside routine context. Open them only when the current question genuinely requires them.

## Read order

```text
AGENTS.md
→ CURRENT_STATE.md
→ COACHING_PROTOCOL.md
→ PHASE1_CODE_TASKS.md
→ active task card
→ target source and tests
→ optional debug material
→ one hint level when requested
```

## Routing table

| User intent | Required context | Do not do automatically |
|---|---|---|
| Think before coding | current contract and source skeleton | provide implementation |
| Ask syntax question | exact local line and tiny API example | complete the function |
| Review an attempt | diff/current function, failing test, current gate | edit code or list every issue |
| Debug a failure | traceback, single diagnostic test, debugger workflow | redesign unrelated code |
| Improve accepted code | acceptance evidence, review ladder, transfer check | jump directly to kernel design |
| Begin C02 | confirmed C01 gate, C02 task card, C01 interface | reopen C01 design without evidence |
| Discuss production mapping | accepted Reference and one next maturity concern | implement future phases |

## Hint policy

Hint files live under `docs/learning/hints/` and are not default context.

Use only the next necessary level:

```text
H0 contract restatement
H1 invariant or conceptual decomposition
H2 shape and axis guidance
H3 relevant PyTorch API guidance
H4 pseudocode or local patch shape
H5 complete solution, only when explicitly requested
```

Do not reveal later levels merely because they exist in the repository.

## Test lanes

```text
learning_debug/     debugger drivers; may fail during work
learning_tasks/     current chapter acceptance; read-only
 tests/             dense repository baseline
learning_transfer/  optional next-maturity checks
```

A transfer test must not silently become a chapter blocker. Promote it only through an explicit task-card update.

## Evidence rule

A task document specifies expected behavior. A passing command establishes observed behavior. Benchmarks and profiler claims require actual measurements on the stated hardware.

## Progress rule

A chapter unlock requires:

1. the chapter acceptance command passes;
2. compile and baseline regressions pass;
3. the learner can explain the core shape and semantic invariant;
4. remaining transfer or production concerns are explicitly labeled as deferred.
