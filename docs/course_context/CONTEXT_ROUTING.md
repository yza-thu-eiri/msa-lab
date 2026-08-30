# Context Routing for Codex

## Goal

Give VS Code Codex enough context to coach the active Phase 2 learned-routing course without flooding the learner with future kernels, hidden acceptance answers, or inactive chapters.

## Branch routing comes first

```text
main
-> stable dense GQA baseline

learn/phase1
-> frozen Phase 1 line
-> C01-C04 correctness References
-> C05 GPU benchmark/profiler evidence

learn/phase2
-> cumulative Phase 2 learning line
-> P2-C01 prepared, not active until learner explicitly starts it
```

Before branch-specific work:

```bash
git branch --show-current
```

The result must match `docs/course_context/CURRENT_STATE.md`. A mismatch is a hard stop; report it instead of switching branches automatically.

## Default read order on `learn/phase2`

```text
branch check
-> AGENTS.md
-> CURRENT_STATE.md
-> CONTEXT_ROUTING.md
-> COACHING_PROTOCOL.md
-> PATCH_GATE_P1_TO_P2-C01.md
-> PHASE2_CODE_TASKS.md
-> active chapter-specific source/task only after activation
```

Do not preload all future implementation details merely because the Phase 2 practice board describes the full route.

## Context layers

### Authoritative Phase 2 course state

- `docs/course_context/CURRENT_STATE.md`;
- `docs/course_context/PATCH_GATE_P1_TO_P2-C01.md`;
- `docs/learning/PHASE2_CODE_TASKS.md`;
- `docs/learning/COACHING_PROTOCOL.md`.

### Frozen Phase 1 semantic Oracles

Read only when the active Phase 2 task needs compatibility or diagnosis:

- `src/msa_lab/contracts/support.py` — raw selection and effective causal support;
- `src/msa_lab/reference/masked_dense.py` — semantic masked-dense Oracle;
- `src/msa_lab/reference/gathered_sparse.py` — gathered fixed-support forward Reference;
- `src/msa_lab/reference/gathered_sparse_backward.py` — fixed-support manual backward Reference.

These are read-only by default. Do not refactor them to make Phase 2 integration shorter or faster.

### Frozen Phase 1 performance evidence

Use only when distinguishing Reference cost from future production execution:

- `benchmarks/reference/benchmark_forward.py`;
- `evidence/p1_c05_gpu_facts.md`;
- profiler tables/traces if the learner explicitly revisits an execution question.

C05 performance issues do not authorize a Phase 2 optimization project.

## Phase 2 chapter routing

### Before P2-C01 activation

Allowed:

- explain the complete Phase 2 route;
- review the transition/course contract;
- discuss P2-C01 theory/top-level design when the learner says to start;
- prepare empty learner-owned scaffolds only after the C01 design is agreed.

Do not implement Index/BlockMax before activation.

### P2-C01 active

Context:

- C01 section of `PHASE2_CODE_TASKS.md`;
- frozen GQA/support notation only as needed;
- learner-owned Index/BlockMax source and narrow C01 fixture.

Cold context:

- Top-k implementation details;
- KL;
- warmup/resume;
- tiny training;
- production kernels.

### P2-C02 active

Add only selection/canonicalization contracts and Phase 1 support compatibility. Keep KL/training cold.

### P2-C03 active

Add one-layer integration and complexity context. Fixed selection remains a control for isolating Index/selection/Main failures.

### P2-C04 active

Add selected-support teacher/student, LSE recall as needed, detach/ownership matrix, and gradient probes. Do not begin continuous training yet.

### P2-C05 active

Add the warmup/sparse state machine and existing seed checkpoint/resume infrastructure. Do not create a parallel checkpoint system.

### P2-C06 active

Add the synthetic routing task, routing metrics, controlled failure/comparison, and later multi-layer promotion. Only here should continuous tiny training become the main experiment.

## Learner-retrospective routing rules

The following Phase 1 concepts normally need only quick recall or direct reuse:

- GQA `Hq/Hkv/G` mapping;
- causal masking and key-axis softmax;
- raw selection versus effective support;
- masked-dense versus gathered execution;
- basic FLOPs/bytes/arithmetic-intensity accounting;
- CUDA Event latency and Reference-vs-production evidence boundaries.

Keep these historically fragile boundaries visible:

- selection versus support versus execution;
- shape/layout/semantic-axis ownership;
- gradient source and writeback ownership;
- LSE as reconstruction/normalization state versus optional differentiable output;
- mathematical GQA reuse versus physical materialization.

When an unfamiliar API appears, give the smallest local example that unblocks the learner. Do not turn syntax into the chapter structure.

## Test visibility

Acceptance tests remain contracts, not default answer sheets.

For a learner first attempt:

1. read the course/chapter contract and agreed scaffold;
2. let the learner implement without detailed acceptance assertions;
3. run the narrow current diagnostic;
4. inspect only the relevant assertion after an observed failure or explicit learner request.

Never copy an independent Oracle into learner source merely to make a test pass.

## Production boundary

Keep these cold during core Phase 2 unless explicitly reopened for planning only:

- vectorized/padded performance surrogates;
- Triton/CUDA kernels;
- packed/CSR work scheduling;
- reverse metadata;
- custom autograd integration;
- online-softmax kernel tiling;
- multi-CTA/hierarchical combine;
- large-N/low-precision production benchmarking.

Phase 2 must establish learned-routing and training semantics before Phase 3 replaces execution backends.

## Intent routing

| User intent | Required context | Do not do automatically |
|---|---|---|
| Review Phase 1 fact | affected frozen Reference/evidence | edit frozen Phase 1 source |
| Review Phase 2 plan | transition + practice board | activate a chapter |
| Start P2-C01 | whole C01 data flow + C01 contract | jump directly to helper code |
| Review learner attempt | active source + narrow observed failure | reveal all future tests/answers |
| Ask syntax/API question | exact local line/shape | reteach unrelated PyTorch basics |
| Discuss performance | C05 evidence + current execution boundary | start Triton/CUDA work |
| Complete a chapter | observed evidence + current task exit | activate the next chapter automatically |

## Transition rule

`P2-C01` is only prepared. When the learner explicitly starts it, update `CURRENT_STATE.md` to mark it active before learner-owned Phase 2 implementation begins. After each chapter gate, propose the exact next state and wait for learner confirmation before advancing.
