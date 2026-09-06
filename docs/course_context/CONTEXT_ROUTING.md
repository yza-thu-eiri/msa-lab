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
-> P2-C01 Reference complete and gated
-> P2-C02 input/output design package prepared, not active
-> P2-C03 and later chapters cold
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
-> prepared design task when a chapter is next
-> active chapter-specific source only after activation and joint decomposition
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

### P2-C01 activation boundary — completed

Prepared local package exists:

```text
docs/learning/P2_C01_INDEX_BLOCKMAX_TASK.md
learning_tasks/phase2/test_p2_c01_index_blockmax.py
learning_debug/phase2/test_p2_c01_debug_cases.py
```

learner 在确认 task card 边界后明确激活了 P2-C01；该 scaffold 现已完成为：

```text
src/msa_lab/reference/index_blockmax.py
```

Allowed:

- review Phase 2 design;
- explain C01 theory/top-level design after the learner explicitly starts;
- agree on the teaching fixture and implementation boundary;
- read the C01 task card after explicit start;
- prepare the minimal learner scaffold only after design agreement and activation.

That boundary has now been satisfied. Do not treat activation as authorization to fill learner TODOs or advance beyond the current checkpoint.

### P2-C01 已完成 — Index / BlockMax Reference

Read:

- C01 section of `PHASE2_CODE_TASKS.md`;
- `docs/learning/P2_C01_INDEX_BLOCKMAX_TASK.md`;
- the Phase-wide teaching fixture;
- only the narrow debugger needed for the current checkpoint;
- detailed acceptance assertions only after an observed failure or explicit learner request.

已完成的 learner Reference：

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

已完成的 checkpoint 边界：

```text
C01-A: q_idx / shared k_idx -> exact scaled token score [B,N,Hkv,N] (complete)
C01-B1: token score -> causal-visible token score (complete)
C01-B2: causal-visible token score -> BlockMax Midx (complete)
C01-C: explainability / API learning annotation (complete)
```

实际 gate 结果：debug 3/3、acceptance 16/16、stable regression 14/14，且
`compileall` 通过。该 Reference 是后续章节的只读输入边界。

### P2-C02 激活前 — 共同设计 Selection

只读：

```text
docs/learning/P2_C02_SELECTION_DESIGN_TASK.md
```

第一次讨论只给定 `Midx` 输入、canonical selection 输出、必要不变量和下游 Phase 1
consumer。不要先展示完整的步骤分解。让 learner 先分析应有哪些 semantic
intermediates、哪些信息属于 ranking、哪些属于最终 metadata；双方确认后才决定
public function、tests、debugger 与完整 scaffold。

当前不得创建或实现 P2-C02 source。Cold:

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
| Start P2-C02 | C02 design task 的输入/输出/不变量；先共同分解 | 直接给出多层布局或创建 scaffold |
| API question | local tensor/line + Phase 2 notes | re-teach unrelated theory |
| Cannot start implementation | determine blocker type | insist on blank-page attempt |
| Review learner attempt | active source + narrow failure | reveal all tests/future answers |
| New tool/domain appears | minimal domain ramp | dump all options/configuration |
| Complete chapter | observed evidence + current exit | activate next chapter automatically |
| Discuss C07 | Gate + transfer context | treat it as a core blocker |

## Transition rule

`P2-C01` 已完成并通过 gate。`P2-C02` 仅准备输入/输出设计卡，尚未激活；下一次
先由 learner 与 coach 共同推导中间步骤，再决定接口、tests 与 scaffold。P2-C03
及后续章节保持 cold。
