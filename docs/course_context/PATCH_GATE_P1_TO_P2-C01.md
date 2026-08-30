# PATCH_GATE_P1_TO_P2-C01

## Status

Phase 1 is complete and frozen. Phase 2 is now declared as the next learning phase on a new cumulative branch:

```text
learn/phase1  -> frozen historical Phase 1 line
learn/phase2  -> cumulative Phase 2 learning line
```

This patch declares the Phase 2 course contract and branch policy. It does **not** implement Index, Top-k, KL, warmup, routing metrics, or training changes.

`P2-C01` is prepared as the next chapter but is not active until the learner explicitly starts it.

## Frozen inputs from Phase 1

Phase 2 reuses the Phase 1 outputs as read-only correctness and performance evidence:

- `src/msa_lab/contracts/support.py` — raw selected-block metadata and effective causal support contract;
- `src/msa_lab/reference/masked_dense.py` — masked-dense semantic Oracle;
- `src/msa_lab/reference/gathered_sparse.py` — selected-only gathered forward Reference;
- `src/msa_lab/reference/gathered_sparse_backward.py` — fixed-selection manual backward Reference;
- `benchmarks/reference/benchmark_forward.py` and `evidence/p1_c05_gpu_facts.md` — Reference execution-cost evidence.

The C01-C04 References remain intentionally transparent. Phase 2 must consume or compare against them rather than refactor them for performance.

## Phase 2 definition

Phase 1 answered:

> Given fixed support, how should sparse GQA attention compute forward and backward correctly?

Phase 2 answers:

> Where does support come from, how is routing trained, when may routing control Main attention, and how do we diagnose routing/training failures?

The Phase 2 end-to-end learning flow is:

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
Index selected-token logits ----------------------> selected-support KL
                                                        │
                                                        └-> Index Q/K gradients
```

Around this forward/loss system sits a recoverable training state machine:

```text
WARMUP_FULL -> SPARSE_TOPK -> checkpoint/resume -> routing diagnostics
```

## Phase 2 route

```text
P2-C01 Index Branch + causal BlockMax
-> P2-C02 Top-k + forced current-local + canonical selection
-> P2-C03 one-layer complete MSA forward + complexity
-> P2-C04 selected-support KL + gradient ownership
-> P2-C05 warmup/sparse switch + exact resume state
-> P2-C06 tiny routing training + diagnostics + multi-layer promotion
├─ optional P2-C07 dense-to-MSA continued pretraining
└─ GATE-P2
```

The six core chapters remain cohesive modules. Do not split them into line-level or single-API chapters.

## Teaching contract inherited from Phase 1

Every new module starts top-down before function-level implementation:

1. state the question the module answers;
2. show the complete input -> intermediate state -> output -> downstream-consumer flow;
3. define tensor semantics, shapes, ownership, invariants, and evidence boundaries;
4. identify what is retained state versus temporary diagnostic state;
5. only then ask the learner for the first meaningful implementation;
6. run one narrow diagnostic first and expand only the first blocker;
7. after local reasoning, reconnect the current checkpoint to the full MSA flow.

Additional learner-specific constraints:

- reuse fluent Phase 1 concepts rather than reteaching GQA, causal masking, softmax axis, basic FLOPs/bytes/AI, or Reference-vs-production boundaries;
- keep `selection -> effective support -> execution` visible whenever routing metadata changes;
- label new tensor semantic axes the first time they appear;
- when gradient ownership is involved, show source, owner, detach boundary, and final parameter destination before local formulas;
- LSE is recalled once when it first becomes teacher-probability state in KL, not retaught as a standalone topic;
- introduce unfamiliar PyTorch syntax only when first reused or when the learner is actually blocked;
- each experiment states what question it answers and what it cannot establish;
- production performance concerns remain awareness-only unless a later phase explicitly promotes them to implementation work.

## Phase 2 execution boundary

Phase 2 is a **transparent PyTorch training-semantics phase**, not a production-kernel phase.

Do not begin during the core Phase 2 route:

- Triton/CUDA attention kernels;
- packed/CSR work scheduling;
- reverse metadata for sparse backward;
- custom `torch.autograd.Function` integration;
- online-softmax production tiling;
- multi-CTA or hierarchical partial combine;
- performance-driven refactors of frozen Phase 1 References.

P1-C05 already established that transparent gathered execution can reduce attention mathematics while remaining latency-dominated by Python control flow, dynamic shapes, synchronization, indexing, and many tiny kernels. Phase 2 therefore uses small, diagnosable workloads and does not attempt to prove production sparse speedup.

## Coding and environment schedule

No new software environment is required. Continue to use the existing repository `.venv` and RTX A4000 / SM86 environment.

The code start is explicit:

```text
P2-C01 webpage theory + top-level design
-> immediately start the first local Index/BlockMax Reference checkpoint
```

C01-C05 use tiny function/module or one-layer fixtures. Continuous training experiments begin only in C06.

## Scale policy

Phase 2 values repeatability and diagnosis over realism.

- use very small hand-computable fixtures for new formulas and contracts;
- promote to one Transformer layer before any whole-model integration;
- keep sequence length, batch size, layer count, `didx`, block size, and `k` small enough that the frozen Reference can be rerun frequently;
- promote to all layers only after single-layer forward/loss/state evidence is green;
- do not use Phase 2 Reference timing as evidence of long-context production performance.

Exact teaching values for `N`, `block_size`, `k`, `didx`, `lambda_kl`, warmup threshold, and diagnostic frequency are finalized at the chapter where they become experimentally meaningful rather than hard-coded in this transition patch.

## Representation contract introduced in Phase 2

Ranked router output and Main execution storage are separate concepts.

```text
ranked Top-k IDs
-> insert current local exactly once
-> remove invalid entries
-> assert distinct visible IDs
-> sort valid block IDs ascending
-> pad tail with -1
-> derive/validate valid_count
```

Canonical runtime/reference representation:

```text
block_ids   [B,N,Hkv,K]
valid_count [B,N,Hkv]
```

Ranked score order is retained only for diagnostics such as margin/ranking analysis. Main attention consumes canonical selection semantics.

## Training ownership contract

The intended final no-value-head ownership is:

| Quantity | LM loss | KL loss |
|---|---:|---:|
| Backbone / residual stream | update | detached |
| Main Q/K/V/O | update | teacher detached |
| Index Q/K | no direct LM update | update |
| selection metadata | non-differentiable | non-differentiable |

P2-C04 must establish this with gradient probes, not code inspection alone.

## Training state contract

The Phase 2 state machine is:

```text
WARMUP_FULL
-> exact update/token threshold
-> SPARSE_TOPK
```

Checkpoint/resume must preserve at least mode, global update step, processed tokens, switch threshold, model/optimizer/scheduler state, RNG, data cursor, and metrics resume marker. Resume must neither repeat warmup nor skip the transition.

## Diagnostic task contract

The core training experiment uses a tiny synthetic task with both local next-token structure and a known remote key/value dependency. The dataset must retain an oracle relevant block label so routing quality is measurable independently of LM loss.

Core evidence families are:

- task: LM loss and retrieval accuracy;
- routing: dense-oracle block recall, learned non-local recall, final selection recall, selected teacher mass, local inclusion, support size, Index/Main entropy;
- training mechanics: gradient norms, parameter deltas, mode/switch/resume markers.

Real-text smoke or dense-to-MSA continued pretraining may be added after the core route, but neither replaces the synthetic routing Oracle.

## Gate P2 definition

Gate P2 does **not** require a fast sparse kernel. It requires a trustworthy learned-routing training system.

The learner must be able to explain and provide evidence for:

- Index shapes, shared Kidx, causal token score, and BlockMax;
- ranked Top-k versus canonical storage and forced-local budget semantics;
- one-layer Index -> Selection -> Phase 1 Main closure;
- selected-support teacher/student construction and KL direction;
- gradient ownership and both detach boundaries;
- warmup -> sparse transition and exact resume behavior;
- a tiny task in which routing quality can be measured against an independent oracle;
- at least one controlled fault and one controlled comparison;
- promotion from single-layer closure to multi-layer use without changing the semantic contracts.

Production execution becomes the next-phase problem.
