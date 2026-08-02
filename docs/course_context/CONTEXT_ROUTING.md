# Context Routing for Codex

## Goal

Give VS Code Codex enough context to coach P1-C04 without flooding the session
with future chapters, complete solutions, stale branch state, or production
kernel material.

## Branch routing comes first

```text
main
→ stable dense GQA baseline
→ no active Phase 1 checkpoint

learn/phase1
→ single cumulative Phase 1 learning line
→ C01, C02, and C03 are completed upstream evidence
→ active P1-C04 numerics and manual gradients
→ P1-C05 remains locked
```

Chapter progress is declared in `CURRENT_STATE.md`, not encoded in additional
branch names. Legacy chapter-named branches are historical only.

Before using branch-specific documents:

```bash
git branch --show-current
```

On `learn/phase1`, the result must match `CURRENT_STATE.md`. A mismatch is a hard
stop; report it instead of switching branches automatically.

## Context layers

### Execution evidence

Highest priority after intentionally obtained:

- current `gathered_sparse_backward.py` source or diff;
- fresh C04 debugger or acceptance output;
- one traced `[b,query,hkv]` row;
- the single acceptance assertion relevant to an observed failure.

### Active learning contract

- `docs/course_context/CURRENT_STATE.md`;
- `docs/learning/COACHING_PROTOCOL.md`;
- `docs/learning/PHASE1_CODE_TASKS.md`;
- `docs/learning/P1_C04_NUMERICS_GRADIENTS_TASK.md`.

### Completed upstream contracts

- `src/msa_lab/contracts/support.py` defines raw metadata validity and effective
  causal support;
- `src/msa_lab/reference/gathered_sparse.py` defines the selected-only forward
  state that C04 manually differentiates;
- `src/msa_lab/reference/masked_dense.py` is the semantic Oracle used only for
  comparison, not as the backward implementation path.

Do not redesign completed upstream files during C04 without explicit
authorization and fresh regression evidence.

### Optional support

- the focused C04 debugger drivers;
- one requested C04 hint level;
- one relevant C04 acceptance assertion after an observed failure;
- C01-C03 tests when checking regressions;
- the low-precision transfer test only after the core C04 gate.

### Cold context

P1-C05+, Index Branch, Top-k, KL, warmup, vectorized/padded surrogates, packed
schedulers, custom autograd integration, Triton/CUDA kernels, online softmax,
reverse metadata, partial combine, and full course archives remain outside
routine C04 context.

## Read order

### First C04 implementation attempt

```text
branch check
→ AGENTS.md
→ CURRENT_STATE.md
→ COACHING_PROTOCOL.md
→ PHASE1_CODE_TASKS.md
→ P1_C04_NUMERICS_GRADIENTS_TASK.md
→ gathered_sparse_backward.py scaffold
→ gathered_sparse.py completed forward
→ support.py completed metadata contract
→ learner reasoning and first C04-A attempt
```

Do not read C04 hints or detailed acceptance assertions by default.

### Review or debugging after an attempt

```text
branch check
→ current backward source or diff
→ observed failure or debugger state
→ only the relevant C04 assertion
→ optional debugger driver
→ one requested hint level
```

## Intent routing

| User intent | Required context | Do not do automatically |
|---|---|---|
| Think before coding | C04 task card and scaffold | open hints or write formulas into source |
| First C04-A attempt | contract, forward source, support contract | implement later checkpoints |
| Syntax/API question | exact line and tiny isolated API example | complete the row loop or backward |
| Review attempt | current code, evidence, active checkpoint | edit learner source without explicit authorization |
| Debug failure | traceback, one relevant assertion, debugger state | redesign C01-C03 |
| Continue checkpoint | next local step after evidence | skip directly to C04-E |
| Complete chapter | C04 core-gate evidence | automatically begin P1-C05 |

## Authorization policy

The hard source-edit rule in `AGENTS.md` applies. Repository preparation has
created the C04 scaffold and read-only learning surfaces, but it has not
authorized Codex to implement the learner's gradient logic.

A user request to review, explain, inspect tests, run commands, commit scaffolds,
or synchronize state does not authorize edits to:

```text
src/msa_lab/reference/gathered_sparse_backward.py
```

unless the user explicitly asks Codex to modify that source. Even with explicit
checkpoint authorization, work incrementally and normally one source file at a
time.

## Hint policy

```text
H0 dependency and shape map
H1 output-layer invariant
H2 softmax-row invariant
H3 score and scatter guidance
H4 local pseudocode structure
H5 complete solution, only when explicitly requested
```

## Test lanes

```text
learning_debug/     focused C04 breakpoint drivers
learning_tasks/     read-only C04 chapter acceptance
C01-C03 acceptance  completed upstream regression evidence
tests/              stable dense baseline
learning_transfer/  optional low-precision maturity probe
```

## C04 gate and progress rule

A C04 core gate requires fresh learner-local evidence that:

1. C04 acceptance passes;
2. C01, C02, and C03 acceptance remain green;
3. compile and dense baseline pass;
4. the learner can trace one row through replayed forward state, output
   backward, softmax/LSE backward, score backward, and original-token writeback;
5. support-external gradients and one-token-support boundaries are explained;
6. production concerns are labeled rather than implemented.

Afterward, propose the exact progress update and wait for learner confirmation
before editing state files. Continue later work on `learn/phase1`.
