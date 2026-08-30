# Context Routing for Codex

## Goal

Give VS Code Codex enough context to respect the complete frozen Phase 1
baseline without flooding the session with Phase 2 scheduling or production
kernel material before a new contract is explicitly activated.

## Branch routing comes first

```text
main
→ stable dense GQA baseline
→ no active Phase 1 checkpoint

learn/phase1
→ single cumulative Phase 1 learning line
→ C01-C04 frozen correctness References
→ C05 frozen GPU facts, benchmark, and profiling evidence
→ Phase 1 complete; no chapter active
```

Chapter progress is declared in `CURRENT_STATE.md`, not encoded in additional
chapter branches. Legacy chapter-named branches are historical only.

Before using branch-specific documents:

```bash
git branch --show-current
```

On `learn/phase1`, the result must match `CURRENT_STATE.md`. A mismatch is a hard
stop; report it instead of switching branches automatically.

## Context layers after the Phase 1 freeze

### Authoritative course state

- `docs/course_context/CURRENT_STATE.md`;
- `docs/course_context/P1_C05_FREEZE.md`;
- `docs/learning/PHASE1_CODE_TASKS.md`;
- `docs/learning/COACHING_PROTOCOL.md`.

### Frozen correctness baseline

- `src/msa_lab/contracts/support.py` — C01 raw metadata and effective causal support;
- `src/msa_lab/reference/masked_dense.py` — C02 semantic Oracle;
- `src/msa_lab/reference/gathered_sparse.py` — C03 selected-only forward Reference;
- `src/msa_lab/reference/gathered_sparse_backward.py` — C04 manual fixed-selection backward.

These files are read-only by default. Do not redesign or refactor them for
style, vectorization, benchmarking, or performance.

### Frozen C05 evidence

- `benchmarks/reference/benchmark_forward.py` — learner-owned forward harness;
- `evidence/p1_c05_gpu_facts.md` — concise benchmark/profiler conclusions;
- `evidence/profiler_tables/minimal_self_time_tables.txt` — minimal raw tables;
- `evidence/profiler_traces/README.md` — local trace reproduction boundary.

Large Chrome trace JSON files remain local and ignored. They explain execution
structure but do not replace CUDA Event latency evidence.

### Retrospective learning support

- `docs/learning/PYTORCH_PHASE1_NOTES.md`;
- completed C01-C04 task cards;
- focused debugger drivers and acceptance tests for a recalled property;
- the C05 harness and evidence when reviewing GPU facts or Profiler concepts.

### Cold context until Phase 2 activation

Vectorized/padded surrogates, packed/CSR schedulers, reverse metadata, custom
autograd integration, Triton/CUDA kernels, online softmax, partial combine,
hierarchical combine, optimizer integration, and end-to-end sparse training
remain outside routine context until a Phase 2 contract explicitly unlocks them.

## Read order in the frozen handoff state

```text
branch check
→ AGENTS.md
→ CURRENT_STATE.md
→ CONTEXT_ROUTING.md
→ COACHING_PROTOCOL.md
→ PHASE1_CODE_TASKS.md
→ P1_C05_FREEZE.md
```

Open frozen source only when:

- the learner asks for retrospective review;
- a specific property must be recalled;
- a future active contract explicitly uses one as Oracle evidence.

## Intent routing

| User intent | Required context | Do not do automatically |
|---|---|---|
| Review C01-C04 | frozen source + relevant notes | refactor the baseline |
| Review C05 | C05 harness + evidence + relevant trace | optimize frozen References |
| Ask a PyTorch API question | exact line + relevant evidence | rewrite an implementation |
| Retrospective bug correction | affected source + acceptance evidence | edit without explicit reopen authorization |
| Plan Phase 2 | current freeze + new top-level contract | start implementation before activation |
| Complete Phase 1 freeze | freeze record + state sync | push or begin Phase 2 automatically |

## Frozen baseline authorization policy

The hard source-edit rule in `AGENTS.md` applies.

A request to review, explain, inspect tests, synchronize state, or prepare a
future phase does not authorize edits to the frozen C01-C04 source files or the
C05 learner-owned harness.

A frozen baseline may be edited only when the learner explicitly requests a
retrospective correction or explicitly reopens it. Any such change must be
followed by fresh regression evidence appropriate to the affected contract.

## Historical Phase 1 gate

The Phase 1 gate was established by learner-local evidence that:

1. C01-C04 acceptance and debugger cases remained green;
2. masked-dense and gathered forward References remained numerically equivalent;
3. C04 manual `dQ/dK/dV` remained validated against autograd and semantic Oracles;
4. C05 smoke, CUDA Event timing, Ksel support ledger, and Profiler paths ran;
5. theoretical FLOPs, Reference latency, and production-kernel performance were
   kept as distinct claims;
6. full compile and stable dense tests passed;
7. frozen C01-C04 blob hashes remained unchanged.

## Next transition rule

No next chapter is prepared. When the learner explicitly requests Phase 2,
design the top-level contract and declare its branch policy before editing
state or implementation files. Do not infer that Phase 2 should continue on
`learn/phase1`.
