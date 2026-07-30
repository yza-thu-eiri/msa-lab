# Context Routing for Codex

## Goal

Provide enough local context to reproduce the webpage project's teaching and reasoning quality without creating a second, competing set of implementation facts.

## Source layers

### Repository execution layer

These are authoritative for the implementation currently present:

- current source code;
- current tests;
- fresh command output;
- task cards under `docs/learning/`.

### Current-state layer

`CURRENT_STATE.md` is a compact routing pointer. It records the current branch, checkpoint, exclusions, and the last inspected snapshot. It does not override fresh code or test output.

### External course layer

The complete course packet, future phases, audit materials, and paper PDF remain outside the repository's routine context. Supply or open them only when the current task genuinely requires deeper paper-level or cross-phase context.

## Current routing table

| Task | Required context | Optional context |
|---|---|---|
| Orient current work | `CURRENT_STATE.md`, `docs/learning/PHASE1_CODE_TASKS.md` | `README.md` |
| P1-C01 implementation | C01 task card, `support.py`, C01 tests | debug workflow |
| P1-C01 debugging | C01 task card, failing test, `PYTEST_DEBUG_WORKFLOW.md`, target code | debug cases |
| P1-C02 planning | C02 task card and current C01 interface | dense backend/reference code |
| P1-C02 implementation | only after C01 completion; C02 task card, `masked_dense.py`, C02 tests | backend contracts |
| Numerical or gradient question | relevant tests and implementation | separately supplied course chapter |
| Future phase planning | only after explicit user request | separately supplied future packet |

## Read order for the current branch

```text
AGENTS.md
→ CURRENT_STATE.md
→ PHASE1_CODE_TASKS.md
→ current task card
→ target code and tests
→ optional support material
```

## Evidence rule

A document specifies a contract; it does not prove the implementation satisfies it. Tests and command output establish observed behavior. Benchmarks and profiler claims require actual measurements on the stated hardware.

## Progress rule

At a confirmed checkpoint:

1. record the exact command and observed result in the task report;
2. update `CURRENT_STATE.md` only when the user requests synchronization;
3. do not unlock the next chapter merely because code was written;
4. require the current chapter's exit criteria and baseline tests.
