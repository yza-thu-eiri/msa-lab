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
-> P2-C02 Reference complete and gated
-> P2-C03 complete; FORWARD HALF CLOSED
-> P2-C04 prepared but not active
```

Before branch-specific work run `git branch --show-current`. It must match `CURRENT_STATE.md`; mismatch is a hard stop.

## Default read order on `learn/phase2`

```text
branch check
-> AGENTS.md
-> CURRENT_STATE.md
-> CONTEXT_ROUTING.md
-> CODE_OWNERSHIP_AND_REPLACEMENT_PLAN.md + FOUNDATION_INTERLUDE_DENSE_REBUILD_TASK.md
   only when reviewing Foundation history or a recorded reopen trigger applies
-> LEARNER_CURRICULUM_PROFILE.md
-> COACHING_PROTOCOL.md
-> PATCH_GATE_P1_TO_P2-C01.md
-> PHASE2_CODE_TASKS.md: Phase overview + active chapter section only
-> PYTORCH_PHASE2_NOTES.md only when API/implementation context is useful
-> active chapter design task
-> active learner scaffold
```

The complete Phase 2 board remains the authoritative roadmap, but do not preload all future chapter detail into an active coding session.

## Context layers

### Authoritative course state/design

- `docs/course_context/CURRENT_STATE.md`;
- `docs/course_context/PATCH_GATE_P1_TO_P2-C01.md`;
- `docs/course_context/LEARNER_CURRICULUM_PROFILE.md`;
- Phase overview + active section of `docs/learning/PHASE2_CODE_TASKS.md`;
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

## Foundation Interlude — complete learning artifact

Foundation Interlude 已完成 dense core 的 learner reconstruction 与 seed/candidate
源码对照。它不改变 P2 章节顺序，也没有创建平行 active runtime。

先读：

```text
docs/course_context/CODE_OWNERSHIP_AND_REPLACEMENT_PLAN.md
docs/learning/FOUNDATION_INTERLUDE_DENSE_REBUILD_TASK.md
```

需要回顾 dense 基础时，按以下学习顺序读取：

```text
dense GQA backend
-> CausalGQAAttention
-> TransformerBlock
-> TinyCausalLM
```

learner candidate 位于 `learning_scratch/`，只作为透明学习实现和差分证据；当前
active dense seed 保持不变。不得把 active-source promotion 当成恢复 P2-C03 的前置
条件。下次 learner 确认后，只恢复 C03 顶层设计；C04+ 继续 cold。

按消费者定点重开 Foundation 内容：

```text
P2-C03 -> attention/backend public boundary 与 shape ownership
P2-C05 -> cfg、module path、state_dict compatibility
P3     -> SDPA、显式 T² intermediates、materialization 与 GPU execution
```

TinyLM/FFN 基础默认不再重讲，除非未来 public model contract 实际变化。

## Chapter routing

### P2-C01 已完成 — Index / BlockMax Reference

Read:

- C01 section of `PHASE2_CODE_TASKS.md` when retrospective review is needed;
- `docs/learning/P2_C01_INDEX_BLOCKMAX_TASK.md`;
- only the narrow debugger/evidence required by a concrete regression question.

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

Treat `stopgrad(x_attn)` and projection ownership as final-interface facts; C03 owns model-level integration, and C04 owns detach/gradient evidence.

实际 gate 结果：debug 3/3、acceptance 16/16、stable regression 14/14，且 `compileall` 通过。该 Reference 是后续章节的只读输入边界。

### P2-C02 已完成 — Selection

共同设计与 learner 实现已经完成：

```text
docs/learning/P2_C02_SELECTION_DESIGN_TASK.md
src/msa_lab/reference/selection.py
```

Public contract：

```text
Midx [B,N,Hkv,Nb]
+ block_size
+ k
-> block_ids   [B,N,Hkv,k]
-> valid_count [B,N,Hkv]
```

共同确认的数据流：

```text
Midx
-> current-local ranking score = +inf
-> stable descending relevance sort
-> take first k values / indices
-> selected value == -inf marks invalid slot
-> valid_count
-> invalid block ID -> Nb sentinel
-> ascending block-ID canonical sort
-> Nb sentinel -> -1 padding
```

Tie contract：relevance 相同时，较小 block ID 优先。local 必须恰好出现一次，并占总预算 `k` 内的一个位置。

实际 gate 结果：debug 3/3、acceptance 19/19、P2-C01 debug regression 3/3、
P2-C01 acceptance regression 16/16、stable regression 14/14，且 `compileall` 与 frozen source/evidence audit 通过。

已完成的 learner-owned work：

- 完成 minimal validation；
- 构造 local index 与 local-aware ranking score；
- 使用 stable ranking 得到 top values / block IDs；
- 从 selected values 推导 validity 与 `valid_count`；
- canonicalize IDs，并把 invalid padding 移至尾部；
- 保持全部 output shape/dtype/device contracts。

该 Reference 作为后续章节的只读 selection 输入边界；除非 learner 明确重新打开，
不要自动重构。不要提前读取后续章节的 detailed acceptance assertions。

P2-C02 与 Foundation 学习收口后：

- C03 integration prepared/not active；
- KL derivation;
- warmup/resume;
- continuous training;
- kernels.

### P2-C03 complete — One-layer integration

Closeout and next-chapter bridge：

```text
docs/learning/P2_C03_CLOSURE_AND_C04_BRIDGE.md
```

The learner-owned `CausalMSAAttention` connects Main projections, detached Index
projections, frozen C01/C02, frozen Phase 1 Main, O/LSE, `o_proj`, fixed control and aux.
Its two debug cases cover real-to-fixed replay and all-visible sparse-to-dense O/LSE.

Treat this forward chain as closed unless a concrete regression reopens it. P2-C04 is the
prepared next chapter, but must not be activated or pre-taught until the learner starts it.

### P2-C04 when active — KL / ownership

Before activation, use only section 11 of
`docs/learning/P2_C03_CLOSURE_AND_C04_BRIDGE.md` to restore the problem boundary. Do not
load implementation details until the learner explicitly starts C04.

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

### P2-C05 when active — Warmup / resume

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

### P2-C06 when active — Tiny routing training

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
| Review P2-C01 | C01 Reference + gate evidence | refactor frozen C01 |
| Review P2-C02 | C02 design task + completed `selection.py` + gate evidence | refactor frozen C02 or reveal future assertions |
| API question | local tensor/line + Phase 2 notes | re-teach unrelated theory |
| Cannot start implementation | determine blocker type | insist on blank-page attempt |
| Review learner attempt | active source + narrow failure | reveal all tests/future answers |
| New tool/domain appears | minimal domain ramp | dump all options/configuration |
| Complete chapter | observed evidence + current exit | activate next chapter automatically |
| Discuss C07 | Gate + transfer context | treat it as a core blocker |

## Transition rule

P2-C01、P2-C02、Foundation dense 学习与 P2-C03 one-layer forward 均已完成，且已
明确标记 `FORWARD HALF CLOSED`。P2-C04 是 prepared next chapter，但仍未激活；
不得自动展开其 KL/gradient 细节。P2-C05 及以后继续 cold。
