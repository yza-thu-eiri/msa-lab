# PATCH_GATE_P1_TO_P2-C01

## Status

Phase 1 is complete and frozen. Phase 2 is declared on the cumulative branch:

```text
learn/phase1  -> frozen Phase 1 line
learn/phase2  -> cumulative Phase 2 line
```

The Phase 2 curriculum has been revised to **V2.1** after a learner retrospective on Phase 1. This patch declares the course/branch/teaching contract only. It does **not** implement Index, Top-k, KL, warmup, routing metrics, or training changes.

`P2-C01` remains prepared but not active until explicitly started.

## Frozen inputs from Phase 1

Phase 2 reuses these read-only correctness/performance inputs:

- `src/msa_lab/contracts/support.py` — raw selection and effective causal support;
- `src/msa_lab/reference/masked_dense.py` — masked-dense semantic Oracle;
- `src/msa_lab/reference/gathered_sparse.py` — gathered fixed-support forward Reference;
- `src/msa_lab/reference/gathered_sparse_backward.py` — fixed-support manual backward Reference;
- `benchmarks/reference/benchmark_forward.py` and `evidence/p1_c05_gpu_facts.md` — transparent Reference execution evidence.

Do not refactor the frozen References for Phase 2 convenience or speed.

## Phase 2 definition

Phase 1 answered:

> Given fixed support, how should sparse GQA attention compute correctly, and how do we validate its forward/backward and Reference execution behavior?

Phase 2 answers:

> Where does support come from, how does routing learn, when may routing control Main attention, and how do we diagnose and reproduce the resulting training system?

Core forward/loss flow:

```text
x_attn
├─ Main Q/K/V ------------------------------------------┐
│                                                      │
└─ stopgrad(x_attn) -> Qidx/Kidx                       │
                         │                              │
                    token score                        │
                         │                              │
                  causal BlockMax                      │
                         │                              │
                     ranked Top-k                      │
                         │                              │
                + current local block                  │
                         │                              │
                canonical block_ids                    │
                         └--------------------------> Phase 1 Main
                                                        │
                                                     O / LSE
                                                        │
                                                        ├-> LM loss
                                                        │
                                              Main teacher probs
                                                        │ detach
                                                        v
Index support logits -----------------------------> routing KL
                                                        │
                                                        └-> Index Q/K gradients
```

Training-control flow:

```text
WARMUP_FULL
-> SPARSE_TOPK
-> checkpoint/resume
-> routing/task diagnostics
```

## Core route and post-Gate transfer

```text
P2-C01 Index Branch + causal BlockMax
-> P2-C02 Top-k + current-local + canonical selection
-> P2-C03 one-layer complete MSA forward + complexity
-> FORWARD HALF CLOSED
-> P2-C04 routing KL + gradient ownership
-> P2-C05 warmup/sparse switch + exact resume
-> P2-C06 tiny routing training + diagnostics + multi-layer promotion
-> GATE-P2

post-Gate optional:
P2-C07 Dense -> MSA transfer / CPT
```

The six core chapters are cohesive modules. Do not split helpers/APIs into chapter-sized units. C07 is a transfer/application extension and is not a Gate blocker.

## V2.1 teaching design

The long-term personal course-design profile is:

```text
docs/course_context/LEARNER_CURRICULUM_PROFILE.md
```

The course should consider technical completeness, dependency order, explanation logic, difficulty growth, implementation feasibility, tool/domain novelty, evidence, failure diagnosis, engineering realism, performance boundary, and long-term code recoverability together. No single dimension should dominate automatically.

### Learner-first, revised

Learner-first does not mean blank-page-first.

When implementation is blocked, distinguish:

```text
concept
vs mathematics-to-tensor mapping
vs PyTorch/API knowledge
vs codebase integration
vs new engineering/tool domain
```

Coaching should provide the minimum useful bridge for the actual blocker while preserving learner ownership of the central reasoning.

### Mathematics-to-code correspondence

For mathematically structured modules, it is valid to progress locally as:

```text
math step
-> tensor/shapes
-> required operation/API
-> learner implementation
-> narrow verification
```

while keeping the whole module visible.

### Learning-oriented comments

The learner may rewrite key comments in their own language to preserve:

```text
math <-> tensor semantics <-> PyTorch operation <-> syntax
```

Do not require exhaustive line-by-line comments.

### New-domain ramp

A genuinely new domain such as profiler analysis, checkpoint/resume, optimizer state, RNG/data-cursor reproducibility, or later kernel programming should begin with problem -> minimal mental model -> minimal example -> project integration. Do not front-load a catalog of advanced options.

### API notes

Add actually learned Phase 2 APIs incrementally to:

```text
docs/learning/PYTORCH_PHASE2_NOTES.md
```

## Phase-wide teaching fixture

Use one small, hand-computable fixture across C01-C04 when practical so the same system grows rather than resetting mental context every chapter.

The exact numbers are finalized when C01 starts, but the fixture should be small enough to inspect token score -> BlockMax -> Top-k/canonical IDs -> Main support -> teacher/student/KL by hand.

Do not force the same fixture when a different boundary case is materially clearer.

## Phase 2 execution boundary

Phase 2 is a transparent PyTorch learned-routing/training-semantics phase, not a production-kernel phase.

Do not begin during the core route:

- Triton/CUDA attention kernels;
- packed/CSR work scheduling;
- reverse metadata for sparse backward;
- custom `torch.autograd.Function` backend integration;
- online-softmax production tiling;
- multi-CTA/hierarchical partial combine;
- performance-driven rewrites of frozen Phase 1 References.

P1-C05 already established why lower theoretical Main FLOPs do not imply a fast host-driven Reference.

## Coding/environment schedule

Continue to use the existing `.venv` and RTX A4000 / SM86 environment.

The first code begins only after P2-C01 is explicitly activated and the webpage establishes the C01 problem/data flow/fixture. Before asking for an independent attempt, check whether the learner needs tensor decomposition or API bridging.

C01-C05 use hand-computable/module/one-layer fixtures. Continuous tiny training begins in C06.

## Scale policy

- use tiny hand-computable cases for new formulas/contracts;
- close one Transformer layer before whole-model promotion;
- keep `N`, batch, layer count, `didx`, block size, and `k` small enough to rerun frozen Oracles frequently;
- promote to all layers only after single-layer forward/loss/state evidence is interpretable;
- never use Phase 2 Reference timing as long-context production-performance evidence.

Exact teaching values for `N`, `block_size`, `k`, `didx`, `lambda_kl`, warmup threshold, and diagnostic cadence are finalized when they become experimentally meaningful.

## Representation contract

Ranked router output and canonical Main execution metadata are distinct:

```text
ranked Top-k IDs
-> guarantee current local exactly once within total budget k
-> remove invalid entries
-> assert distinct visible IDs
-> sort valid block IDs ascending
-> pad tail with -1
-> derive/validate valid_count
```

Canonical representation:

```text
block_ids   [B,N,Hkv,k]
valid_count [B,N,Hkv]
```

Ranked order is retained only for diagnostics; Main consumes canonical semantics.

## Training ownership contract

Final intended no-value-head ownership:

| Quantity | LM loss | Routing KL |
|---|---:|---:|
| Backbone / residual stream | update | detached |
| Main Q/K/V/O | update | teacher detached |
| Index Q/K | no direct final-path LM update | update |
| selection metadata | non-differentiable | non-differentiable |

C04 must prove this with observed gradient/parameter evidence.

## KL/reduction contract

C04 must establish both selected-support and full-causal-support forms needed by C05.

Default reduction contract:

```text
compute KL per (batch, query, Hkv-group)
-> mask invalid/no-support rows
-> mean over valid rows
```

Training loss contract:

```text
loss = lm_loss + lambda_kl * kl_loss
```

`lambda_kl`, KL mode/support mode, and reduction must be explicit config/metric state rather than hidden constants.

## Training state contract

```text
WARMUP_FULL
-> exact update/token threshold
-> SPARSE_TOPK
```

Warmup meaning:

- Main uses full causal attention;
- Index receives full-support routing supervision;
- selection may be logged but does not yet control Main.

Sparse meaning:

- canonical Top-k selection controls Main;
- routing KL uses the selected-support contract.

Checkpoint/resume must preserve at least mode, global update step, processed tokens, switch threshold, model/optimizer/scheduler state, RNG, data cursor, and metrics resume marker. Resume must neither repeat nor skip the transition.

Reuse and extend the existing resume infrastructure rather than inventing a parallel system.

## Tiny training/diagnostic contract

Core training uses a synthetic task with local next-token structure and a known remote key/value dependency. Store the oracle remote block label so routing can be evaluated independently of LM loss.

Begin C06 with a minimal metric spine, for example:

- LM loss;
- retrieval accuracy;
- learned non-local recall;
- selected teacher mass;
- Index gradient/parameter-delta evidence;
- warmup/sparse mode.

Unlock deeper metrics such as entropy, margin, dense diagnostics, support size, or score recall when a concrete diagnosis requires them.

C06 must include one deliberate fault and one controlled comparison, but not a large ablation grid.

## Reproducibility/official-shadow contract

By Gate P2, retain a compact run manifest for the key training evidence:

```text
config / seed / mode-switch settings / checkpoint identity / key metrics
```

Also perform a lightweight paper/official-public-code shadow for the routing path, especially BlockMax -> Top-k -> sparse/canonical IDs and public representation conventions. This is semantic verification, not kernel study.

## Gate P2

Gate P2 requires a trustworthy learned-routing training system, not a fast sparse kernel.

The learner must explain and provide observed evidence for:

- Index shapes/shared Kidx/causal token score/BlockMax;
- ranked Top-k vs canonical storage and forced-local budget semantics;
- one-layer Index -> Selection -> Phase 1 Main closure;
- selected/full-support teacher/student and KL reduction/direction;
- both detach boundaries and gradient ownership;
- warmup -> sparse transition and exact resume;
- synthetic task with independent routing oracle;
- minimal routing/task/training diagnostics;
- one controlled fault and one controlled comparison;
- single-layer -> multi-layer promotion without semantic drift;
- compact reproducibility manifest;
- lightweight official/paper routing shadow.

## Post-Gate P2-C07 — optional Dense -> MSA transfer / CPT

C07 asks a different question from the core route:

> Can the already-validated Phase 2 machinery be used to add a new Index/router to an existing dense model without needlessly destroying the dense model's learned capability?

If executed, focus on:

```text
load dense checkpoint
-> add/init Index Q/K
-> verify dense Main behavior is preserved before sparse control
-> warm up Index while Main remains full
-> switch to sparse
-> measure the immediate degradation, routing quality, and continued-training recovery
```

Trigger only when checkpoint/data/budget make the experiment informative. Understanding the conversion path is useful even if the full CPT experiment is deferred.

Optional real-text sanity may also be performed after the core Gate when useful, but it does not replace the synthetic routing Oracle.

Production execution becomes the next-phase problem.
