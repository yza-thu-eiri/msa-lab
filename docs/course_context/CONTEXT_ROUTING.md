# Context Routing for Codex

## Goal

Give VS Code Codex enough context to respect the frozen P1-C01 through P1-C04
correctness baseline without flooding the session with future chapters or
production kernel material before P1-C05 is explicitly activated.

## Branch routing comes first

```text
main
→ stable dense GQA baseline
→ no active Phase 1 checkpoint

learn/phase1
→ single cumulative Phase 1 learning line
→ C01, C02, C03, C04 are completed frozen correctness evidence
→ no chapter active immediately after the C04 freeze
→ P1-C05 prepared as the next chapter, but not active yet
```

Chapter progress is declared in `CURRENT_STATE.md`, not encoded in additional
chapter branches. Legacy chapter-named branches are historical only.

Before using branch-specific documents:

```bash
git branch --show-current
```

On `learn/phase1`, the result must match `CURRENT_STATE.md`. A mismatch is a hard
stop; report it instead of switching branches automatically.

## Context layers while C04 is frozen

### Authoritative course state

- `docs/course_context/CURRENT_STATE.md`;
- `docs/course_context/P1_C04_FREEZE.md`;
- `docs/learning/PHASE1_CODE_TASKS.md`;
- `docs/learning/COACHING_PROTOCOL.md`.

### Frozen correctness baseline

- `src/msa_lab/contracts/support.py` — C01 raw metadata and effective causal support;
- `src/msa_lab/reference/masked_dense.py` — C02 semantic Oracle;
- `src/msa_lab/reference/gathered_sparse.py` — C03 selected-only forward Reference;
- `src/msa_lab/reference/gathered_sparse_backward.py` — C04 manual fixed-selection backward.

These files are read-only by default after the freeze. Do not redesign or
refactor them for style, vectorization, or performance.

### Retrospective learning support

- `docs/learning/PYTORCH_PHASE1_NOTES.md`;
- completed C01-C04 task cards;
- focused debugger drivers;
- acceptance tests when checking a specific historical property;
- optional C04 low-precision transfer only when explicitly requested.

### Cold context until activation

P1-C05+, Index Branch, Top-k, KL, warmup, vectorized/padded surrogates, packed
schedulers, custom autograd integration, Triton/CUDA kernels, online softmax,
reverse metadata, partial combine, and full production scheduling remain outside
routine context until their course step is explicitly activated.

## Read order in the frozen handoff state

```text
branch check
→ AGENTS.md
→ CURRENT_STATE.md
→ P1_C04_FREEZE.md
→ PHASE1_CODE_TASKS.md
→ COACHING_PROTOCOL.md
```

Open C01-C04 source only when:

- the learner asks for retrospective review;
- a specific property must be recalled;
- the next active chapter explicitly uses one as baseline evidence.

## Intent routing

| User intent | Required context | Do not do automatically |
|---|---|---|
| Review C01-C04 | frozen source + relevant notes | refactor the baseline |
| Ask a PyTorch API question | exact line + `PYTORCH_PHASE1_NOTES.md` | rewrite the implementation |
| Retrospective bug correction | affected source + acceptance evidence | edit without explicit reopen authorization |
| Prepare P1-C05 | CURRENT_STATE + future C05 task card | activate or benchmark before learner says start |
| Complete C04 freeze | freeze record + state sync | begin P1-C05 automatically |

## Frozen baseline authorization policy

The hard source-edit rule in `AGENTS.md` applies.

A request to review, explain, inspect tests, synchronize state, or prepare the
next chapter does not authorize edits to the frozen C01-C04 source files.

A frozen baseline may be edited only when the learner explicitly requests a
retrospective correction or explicitly reopens it. Any such change must be
followed by fresh regression evidence appropriate to the affected contract.

## Historical C04 gate

The frozen C04 core gate was established by learner-local evidence that:

1. C04 acceptance passed;
2. C01, C02, and C03 acceptance remained green;
3. compileall and dense baseline passed;
4. one row could be traced through replayed forward state, output backward,
   softmax/LSE backward, score backward, and original-token writeback;
5. support-external gradients and one-token-support boundaries were explained;
6. production concerns were explicitly deferred.

## Next transition rule

P1-C05 is only `prepared_next_chapter`. When the learner explicitly says to
start or activate P1-C05, update `CURRENT_STATE.md` first and then route only the
C05 task card and evidence surfaces required by that chapter.
