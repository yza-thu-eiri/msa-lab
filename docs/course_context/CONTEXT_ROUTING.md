# Context Routing for Codex

## Goal

Give VS Code Codex enough context to coach the active Phase 2 learned-routing course without flooding the learner with future kernels, inactive chapters, hidden acceptance answers, or unrelated APIs.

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
-> Phase 2 V2.1 curriculum prepared
-> P2-C01 execution package prepared
-> P2-C01 not active until explicitly started
```

Before branch-specific work run `git branch --show-current`. It must match `CURRENT_STATE.md`; mismatch is a hard stop.

## Default read order on `learn/phase2`

```text
branch check
-> AGENTS.md
-> CURRENT_STATE.md
-> CONTEXT_ROUTING.md
-> LEARNER_CURRICULUM_PROFILE.md
-> COACHING_PROTOCOL.md
-> PATCH_GATE_P1_TO_P2-C01.md
-> PHASE2_CODE_TASKS.md: Phase overview + prepared/active chapter section only
-> PYTORCH_PHASE2_NOTES.md only when API/implementation context is useful
-> active chapter-specific task/source only after activation
```

The complete Phase 2 board remains the authoritative roadmap, but do not preload all future chapter detail into an active coding session.

## Context layers

### Authoritative course state/design

- `docs/course_context/CURRENT_STATE.md`;
- `docs/course_context/PATCH_GATE_P1_TO_P2-C01.md`;
- `docs/course_context/LEARNER_CURRICULUM_PROFILE.md`;
- Phase overview + prepared/active section of `docs/learning/PHASE2_CODE_TASKS.md`;
- `docs/learning/COACHING_PROTOCOL.md`.

### Phase 1 handoff

Use when the learner needs a compact reminder of the frozen technical baseline:

- `docs/course_context/PHASE1_SUMMARY.md` — technical handoff;
- `docs/course_context/PHASE1_LEARNING_RETROSPECTIVE.md` — learner/pacing retrospective.

Do not substitute the retrospective for technical contracts or vice versa.

### API/implementation learning notes

- `docs/learning/PYTORCH_PHASE1_NOTES.md` — Phase 1 carry-over;
- `docs/learning/PYTORCH_PHASE2_NOTES.md` — add only APIs actually learned/reused.

Do not use API notes as a reason to pre-teach future syntax.

### Frozen Phase 1 semantic Oracles

Read only when the active Phase 2 checkpoint needs compatibility or diagnosis:

- `src/msa_lab/contracts/support.py`;
- `src/msa_lab/reference/masked_dense.py`;
- `src/msa_lab/reference/gathered_sparse.py`;
- `src/msa_lab/reference/gathered_sparse_backward.py`.

These remain read-only by default.

### Frozen Phase 1 performance evidence

Use only when distinguishing transparent Reference cost from production execution:

- `benchmarks/reference/benchmark_forward.py`;
- `evidence/p1_c05_gpu_facts.md`;
- profiler evidence only when an execution question genuinely requires it.

Phase 2 does not optimize frozen References.

## Phase 2 route

```text
P2-C01 Index / causal BlockMax
-> P2-C02 Selection contract
-> P2-C03 one-layer MSA integration + complexity
-> FORWARD HALF CLOSED
-> P2-C04 KL / gradient ownership
-> P2-C05 warmup / switch / exact resume
-> P2-C06 tiny routing training + diagnostics + multi-layer promotion
-> GATE-P2

post-Gate optional:
P2-C07 Dense -> MSA transfer / CPT
```

C07 is not visually or semantically part of the core Gate route.

## Chapter routing

### Before P2-C01 activation

Prepared local package exists:

```text
docs/learning/P2_C01_INDEX_BLOCKMAX_TASK.md
learning_tasks/phase2/test_p2_c01_index_blockmax.py
learning_debug/phase2/test_p2_c01_debug_cases.py
```

No learner-owned `src/msa_lab/reference/index_blockmax.py` exists yet by design.

Allowed:

- review Phase 2 design;
- explain C01 theory/top-level design after the learner explicitly starts;
- agree on the teaching fixture and implementation boundary;
- read the C01 task card after explicit start;
- prepare the minimal learner scaffold only after design agreement and activation.

Do not run the prepared C01 acceptance/debug files before the scaffold exists. Do not implement Index/BlockMax while C01 is merely prepared.

### P2-C01 active — Index / BlockMax

Read:

- C01 section of `PHASE2_CODE_TASKS.md`;
- `docs/learning/P2_C01_INDEX_BLOCKMAX_TASK.md`;
- the Phase-wide teaching fixture;
- only the narrow debugger needed for the current checkpoint;
- detailed acceptance assertions only after an observed failure or explicit learner request.

Planned learner source:

```text
src/msa_lab/reference/index_blockmax.py
```

Prepared public mathematical interface:

```text
q_idx [B,N,Hkv,didx]
k_idx [B,N,1,didx]
-> causal token score / BlockMax
-> Midx [B,N,Hkv,Nb]
```

Treat `stopgrad(x_attn)` and projection ownership as final-interface facts; the first C01 Reference isolates the Qidx/Kidx -> Midx mathematical scoring problem. C03 owns model-level integration, and C04 owns detach/gradient evidence.

Cold:

- Top-k implementation;
- KL derivation;
- warmup/resume;
- continuous training;
- kernels.

### P2-C02 active — Selection

Add:

```text
ordinary Top-k
-> forced current-local within budget
-> ranked vs canonical representation
-> edge cases
-> Phase 1 support compatibility
```

Keep training/KL cold.

### P2-C03 active — One-layer integration

Before edits, make the relevant repository integration map visible: model/block/attention/backend and the intended Index/Selection integration surface.

Use fixed selection as a control, then real C01+C02 selection. Close the forward half explicitly before C04.

### P2-C04 active — KL / ownership

Progress internally rather than front-loading the whole chapter:

```text
why extra routing supervision is needed
-> construct teacher/student
-> implement/verify teacher/student
-> KL + reduction + lambda
-> selected-support to full-support transfer
-> detach/ownership
-> gradient probes
```

Use mathematics-to-tensor-to-code correspondence. Recall LSE only as needed.

### P2-C05 active — Warmup / resume

Treat training state/checkpoint/resume as a new engineering domain.

Ramp:

```text
warmup feedback intuition
-> minimal mode/step/threshold state machine
-> inspect existing seed resume infrastructure
-> identify Phase 2 state delta
-> integrate exact checkpoint/resume
-> controlled resume fault
```

Do not create a parallel checkpoint system.

### P2-C06 active — Tiny routing training

Begin with task/oracle validation and a minimal metric spine. Add diagnostic metrics only when a concrete question requires them.

Progress:

```text
task/oracle
-> tiny overfit sanity
-> single-layer short run
-> minimal routing/training metrics
-> diagnose if needed
-> one controlled fault
-> one controlled comparison
-> multi-layer promotion
-> Gate evidence bundle
```

Continuous training becomes the main experiment only here.

### Gate P2

Require core learned-routing semantics, training state, diagnostics, reproducibility manifest, and a lightweight official-code/paper shadow for the routing representation. No production kernel evidence is required.

### Post-Gate P2-C07

Optional Dense -> MSA transfer/CPT. Trigger only if checkpoint/data/budget make the experiment informative. It is a transfer/application chapter, not unfinished core MSA semantics.

## Learner-retrospective routing

Normally reuse with quick recall/direct use:

- GQA `Hq/Hkv/G`;
- causal masking/key-axis softmax;
- raw selection vs effective support;
- masked-dense vs gathered execution;
- FLOPs/bytes/AI basics;
- CUDA Event and Reference-vs-production evidence boundaries.

Keep visible when relevant:

- selection vs support vs execution;
- semantic tensor axes/layout ownership;
- gradient source/owner/detach/destination;
- LSE reconstruction/normalization role;
- mathematical GQA reuse vs physical materialization.

If the learner understands semantics but cannot implement, distinguish whether the blocker is tensor decomposition, API knowledge, codebase integration, or a new domain. Do not automatically return to theory.

## Learning-oriented comments

Learner-written comments may be part of checkpoint completion when they preserve math/tensor/API correspondence. Do not demand exhaustive line comments.

## Test visibility

Acceptance tests are contracts, not answer sheets. Use course contract + scaffold first; inspect only the relevant assertion after observed failure or explicit request.

## Production boundary

Keep cold during core Phase 2 unless explicitly reopened for planning:

- performance surrogates;
- Triton/CUDA kernels;
- packed/CSR scheduling;
- reverse metadata;
- custom autograd backend replacement;
- online-softmax tiling;
- multi-CTA/hierarchical combine;
- large-N/low-precision production benchmarking.

## Intent routing

| User intent | Required context | Do not do automatically |
|---|---|---|
| Review Phase 1 result | `PHASE1_SUMMARY` + affected frozen evidence | reopen/edit P1 |
| Review Phase 2 plan | transition + practice-board overview + learner profile | activate a chapter |
| Start P2-C01 | C01 flow + task card + teaching fixture + implementation readiness | jump to helper code |
| API question | local tensor/line + Phase 2 notes | re-teach unrelated theory |
| Cannot start implementation | determine blocker type | insist on blank-page attempt |
| Review learner attempt | active source + narrow failure | reveal all tests/future answers |
| New tool/domain appears | minimal domain ramp | dump all options/configuration |
| Complete chapter | observed evidence + current exit | activate next chapter automatically |
| Discuss C07 | Gate + transfer context | treat it as a core blocker |

## Transition rule

`P2-C01` remains prepared only. Explicit learner activation is required before learner-owned Phase 2 implementation begins. After each gate, propose state update and wait for confirmation.
