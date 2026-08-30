# Phase 2 Learned-Routing Practice Board

## Goal

Build a trustworthy learned-support MSA training system on top of the frozen Phase 1 Main correctness baseline.

Phase 2 is organized around six cohesive modules:

```text
Index/BlockMax
-> Selection contract
-> One-layer full MSA
-> KL/gradient ownership
-> Warmup/resume state machine
-> Tiny routing training
-> GATE-P2
```

The learner owns the first meaningful reasoning and implementation attempt. Each chapter begins with the whole data flow and module boundary before function-level work.

## Current status

| Chapter | Status | Primary question | Main evidence |
|---|---|---|---|
| P2-C01 Index + BlockMax | PREPARED — NOT ACTIVE | How do we cheaply score every visible block? | hand case + shape/causal acceptance |
| P2-C02 Selection Contract | NOT STARTED | How do scores become legal Main metadata? | deterministic Top-k/local/canonical tests |
| P2-C03 Full One-layer MSA | NOT STARTED | How do Index, Selection, and Main close correctly? | fixed-selection isolation + integrated forward |
| P2-C04 KL + Ownership | NOT STARTED | How does Index learn without auxiliary-gradient leakage? | hand KL + gradient matrix |
| P2-C05 Warmup + Resume | NOT STARTED | When may routing control Main, and can state resume exactly? | transition/resume trajectories |
| P2-C06 Tiny Routing Training | NOT STARTED | Does routing actually learn a known remote dependency? | task/routing/state metrics + fault/comparison |
| P2-C07 Optional CPT | OPTIONAL | Can a dense checkpoint transition to MSA? | conversion sanity if triggered |
| GATE-P2 | NOT STARTED | Is learned-routing training trustworthy? | full evidence bundle |

`CURRENT_STATE.md` is the authoritative routing pointer. A prepared chapter is not active until the learner explicitly starts it.

## Phase 2 learning rules

For every core chapter use the same sequence:

```text
A. Global position / Why
B. Whole data flow
C. New theory only
D. Shape + semantic + ownership contracts
E. Module design
F. Learner first implementation
G. One narrow diagnostic
H. Acceptance / evidence
I. Interpretation and evidence boundary
J. Reconnect to full MSA route
```

Do not turn individual APIs, helper functions, or algebraic substeps into separate chapters.

### Carry directly from Phase 1

Do not reteach from zero unless the learner asks:

- `Hq/Hkv/G` GQA mapping;
- causal masking and key-axis softmax;
- raw block selection versus effective causal token support;
- masked-dense Oracle versus gathered selected-token execution;
- FLOPs, bytes, arithmetic intensity, and theoretical-vs-observed performance boundaries;
- CUDA Event timing basics.

### Keep visible because historically fragile

- `selection -> support -> execution` boundary;
- tensor semantic axes and grouped/row/selected layouts;
- source and destination of gradients;
- LSE role when it becomes teacher-probability state;
- mathematical GQA sharing versus physical materialization;
- profiler evidence only when an execution question genuinely requires it.

## Fixed Phase 2 notation

| Symbol | Meaning |
|---|---|
| `B` | batch size |
| `N` | causal sequence length |
| `Hq` | Main query-head count |
| `Hkv` | KV-head count and Index group count |
| `G=Hq/Hkv` | Main query heads per KV group |
| `D` | Main head dimension |
| `didx` | Index head dimension |
| `Bk` | key-block size |
| `Nb=ceil(N/Bk)` | number of key blocks |
| `k` | total selected-block budget, including current local block |

Core Index shapes:

```text
X / x_attn  [B,N,dmodel]
Qidx        [B,N,Hkv,didx]
Kidx        [B,N,1,didx]
Sidx        [B,N,Hkv,N]
Midx        [B,N,Hkv,Nb]
```

Canonical selection:

```text
block_ids   [B,N,Hkv,k]
valid_count [B,N,Hkv]
```

## P2-C01 — Index Branch + Causal BlockMax

### Why

Answer one complete question:

> How can every query/GQA group cheaply scan the full causal history and produce block relevance without reusing expensive Main Q/K dimensions?

### Whole data flow

```text
x_attn [B,N,dmodel]
-> stopgrad(x_attn)
-> Wq_idx / Wk_idx
-> Qidx [B,N,Hkv,didx], Kidx [B,N,1,didx]
-> causal token scores Sidx [B,N,Hkv,N]
-> per-block visible-token max
-> Midx [B,N,Hkv,Nb]
```

### New theory

- one Index Q head per KV group;
- shared Index K head across groups;
- scaled token score in `didx`;
- causal visibility inside full and partial blocks;
- no-visible-token block score is `-inf`;
- BlockMax is the paper path; block mean is only a teaching counterexample;
- Index remains `O(N^2)` but with a smaller coefficient.

### Learner implementation scope

First local code checkpoint begins immediately after webpage theory/top-level design. Implement only a transparent PyTorch Index/BlockMax Reference and its narrow fixtures. Do not implement Top-k in C01.

### Required diagnostics

At minimum:

1. one block with one strong token and several weak tokens;
2. current partial block with only causal prefix visible;
3. future-only block returning `-inf`;
4. two groups with different Qidx but shared Kidx;
5. shape/device/dtype contract.

### Exit

Learner can draw the entire flow, hand-compute one tiny score/BlockMax case, explain shared Kidx cost, explain the future-only sentinel, and pass C01 acceptance without using Phase 2 future test assertions as an answer sheet.

### Delivery to C02

`Midx`, visible-block semantics, deterministic shape contract, and a small Index complexity ledger.

---

## P2-C02 — Top-k + Current Local + Canonical Selection

### Why

Answer:

> How do block relevance scores become deterministic, fixed-budget metadata that the frozen Phase 1 Main can safely consume?

### Whole data flow

```text
Midx
-> ranked visible block IDs
-> Top-k candidate set
-> guarantee current local block exactly once
-> enforce total budget k
-> remove invalid/future entries
-> assert distinct
-> canonical sort by block ID
-> tail pad -1
-> valid_count
-> Phase 1 support/Main consumer
```

### New theory

- exp-free ranking: softmax is unnecessary for selection order;
- current local occupies one slot inside total `k`, not an extra slot;
- early queries may have fewer than `k` visible blocks;
- deterministic tie behavior;
- ranked representation versus canonical execution/storage representation;
- selection is non-differentiable metadata.

### Contract emphasis

Keep these three layers visually separate throughout C02:

```text
ranking
!= selection semantics
!= canonical Main storage
```

Canonical valid block IDs are distinct and ascending; `-1` is tail padding only; `valid_count <= k`.

### Required diagnostics

- `k=1`;
- local already present in ranked Top-k;
- local absent and must replace/occupy a budget slot;
- fewer visible blocks than `k`;
- ties;
- future-only `-inf` blocks;
- no duplicate local insertion;
- round-trip into the frozen Phase 1 support contract.

### Exit

Learner can explain exactly why the Main consumer must not depend on ranking order, why local is not `k+1`, and why canonicalization is a semantic/storage adapter rather than another routing algorithm.

### Delivery to C03

Deterministic `block_ids`, `valid_count`, ranked diagnostics, local invariant, and Phase 1 compatibility evidence.

---

## P2-C03 — One-layer Complete MSA Forward + Complexity

### Why

Answer:

> If Index, selection, and fixed-support Main are individually correct, are they connected correctly inside one attention layer?

### Whole data flow

```text
x_attn
├-> Main Q/K/V -----------------------------┐
└-> stopgrad(x_attn) -> Index -> Selection  │
                                             v
                                  frozen Phase 1 Main
                                             │
                                             v
                                           O/LSE
                                             │
                                             v
                                            Wo
```

### New theory

Main conceptual addition is integration, not new attention algebra.

Complexity ledger:

```text
Index term ~ Hkv * didx * N^2
Main term  ~ 4 * Hq * D * N * k * Bk
```

Learner must reason about which term dominates as `N`, `didx`, `k`, and `Bk` change. The ledger excludes metadata, Top-k, KL, launch, and Python Reference overhead.

### Integration progression

1. one Transformer layer with fixed selection;
2. replace fixed selection with real C01+C02 output;
3. isolate failures by checking Index, selection, and Main outputs separately;
4. only after one-layer closure prepare multi-layer promotion later in C06.

Do not modify the frozen Phase 1 Main implementation to make integration easier.

### Required diagnostics

- fixed-selection integration as a control;
- all-visible / maximal legal support sanity;
- real Index/selection path;
- output/LSE contract;
- Index/Main intermediate availability for later KL and diagnostics;
- at least two small `N`/budget configurations to inspect the complexity split.

### Exit

Learner can draw the full one-layer system, identify every tensor consumer, reproduce the complexity ledger, and localize an integration failure to Index, selection, or Main rather than treating the layer as one opaque function.

### Delivery to C04

One-layer MSA forward, Main O/LSE or reconstruction state, selected support, Index token logits/state needed for KL, and explicit parameter ownership map.

---

## P2-C04 — Selected-support KL + Gradient Ownership

### Why

Answer:

> Top-k is non-differentiable, so how do Index Q/K receive direct routing supervision without allowing the auxiliary loss to update the wrong system?

### Whole data flow

```text
selected effective token support
├-> Main per-Q-head logits -> per-head softmax -> group probability average -> detach teacher
└-> Index selected-token logits -> group student softmax

teacher || student
-> selected-support KL
-> Wq_idx / Wk_idx only
```

LM loss remains the Main/backbone training path.

### New theory

- teacher probabilities are computed per Main Q head first, then averaged across the GQA group;
- averaging logits before softmax is not equivalent;
- KL direction is `D_KL(stopgrad(P_teacher) || P_idx)`;
- Index input uses `stopgrad(x_attn)`;
- selection remains non-differentiable;
- selected-support KL has a blind spot for important unselected blocks;
- LSE is recalled here only as needed to recover/reuse Main probability normalization state.

### Ownership map

| Parameter family | LM | KL |
|---|---:|---:|
| Backbone | update | detached |
| Main Q/K/V/O | update | teacher detached |
| Index Q/K | no direct final-path LM update | update |
| selection | non-diff | non-diff |

### Mandatory gradient probes

Run controlled probes that separately change:

- teacher detach;
- Index-input detach;
- `lambda_kl` / KL enabled state;
- fixed selection versus learned selection where useful for isolation.

Inspect actual gradient norms and/or parameter deltas. Code inspection is insufficient evidence.

### Required hand check

At least one tiny selected-support example must be computed by hand: Main per-head probabilities, group teacher, Index student, and KL.

### Exit

Learner can explain both detach boundaries before seeing local formulas, distinguish probability-average from logit-average, state exactly which loss owns each parameter family, and prove the ownership matrix with gradients.

### Delivery to C05

Correct KL interface, selected/full-support modes needed for warmup, ownership tests, and metrics hooks for KL/grad norms.

---

## P2-C05 — Warmup / Sparse Switch / Exact Resume State Machine

### Why

Answer:

> Why can a mathematically correct sparse path still fail from step zero, and how do we make routing authority a recoverable training state rather than scattered conditionals?

### Whole state flow

```text
WARMUP_FULL
Main: full causal support
Index: full-support KL
selection: diagnostic only
        │
 exact update/token threshold
        v
SPARSE_TOPK
Main: C02 selection controls support
Index: selected-support KL
        │
 checkpoint / resume preserves exact mode and cursor
```

### New theory

- random early router + moving Main teacher creates a harmful feedback loop;
- warmup solves routing initialization/teacher alignment, not the need for KL;
- distinguish micro-step from optimizer/global update step;
- training mode is explicit state;
- exact resume must preserve transition semantics and next-data identity.

### Saved state

At least:

```text
mode
global_update_step
processed_tokens
switch_threshold
model
optimizer
scheduler
RNG
data_cursor
metrics_resume_marker
```

Use existing seed resume infrastructure rather than creating a parallel checkpoint system.

### Required diagnostics

- state immediately before the switch;
- state immediately after the switch;
- checkpoint/resume before switch;
- checkpoint/resume after switch;
- one deliberate missing/wrong mode or threshold fault showing trajectory divergence;
- support/KL-path markers proving the correct branch ran.

### Exit

Learner can explain the feedback loop, represent warmup/sparse behavior as a state machine, identify the authoritative step counter, and show that resumed execution neither repeats nor skips warmup.

### Delivery to C06

A reliable training-mode interface, resume assertions, mode/switch metrics, and a one-layer training path ready for repeated tiny experiments.

---

## P2-C06 — Tiny Routing Training + Diagnostics + Multi-layer Promotion

### Why

Answer:

> Does the router actually learn to find a known remote dependency, or is the training loop merely running?

### Task contract

Use a tiny synthetic sequence containing both local next-token structure and one known remote key/value dependency:

```text
local pattern
-> distractor blocks
-> remote [key,value] block
-> more distractors
-> query near sequence end
-> target = stored value
```

The generator stores the oracle remote block label. Train/validation RNG streams are disjoint. Start with exactly one matching remote key.

### Evidence families

#### Task

- LM loss;
- retrieval-target accuracy.

#### Routing

- low-frequency dense Main diagnostic oracle;
- final selection recall;
- learned non-local recall excluding forced-local credit;
- selected global teacher mass;
- optional score recall / kth margin;
- local inclusion;
- effective support size;
- Index/Main entropy.

#### Training mechanics

- Index/Main/backbone grad norms;
- parameter deltas;
- optimizer step;
- warmup/sparse mode;
- switch and resume markers.

### Diagnosis order

```text
loss not improving
-> optimizer / parameter delta
-> gradient ownership
-> mode / switch / resume
-> routing recall / mass
-> Main correctness
-> data learnability
```

### Controlled evidence

Run at least:

1. one deliberate fault that produces an interpretable failure;
2. one controlled comparison with a written hypothesis before execution.

Candidates include warmup versus step-zero sparse, correct detach versus fault, dynamic routing versus budget-matched fixed pattern, or max versus mean as a teaching mechanism comparison. Do not run a large ablation grid.

### Multi-layer promotion

Only after single-layer tiny training is interpretable:

```text
single-layer closure
-> all layers use independent Index parameters
-> per-layer routing metrics
-> regression of previous one-layer semantics
```

Do not change the selection/KL/state contracts during promotion.

### Exit

Learner can prove optimizer updates, distinguish task success from routing success, explain why forced local can inflate naive recall, diagnose one failure using the agreed order, survive warmup->sparse->resume, and show multi-layer promotion without semantic drift.

### Delivery to Gate P2

Tiny training run, routing/task/state metrics, gradient ownership evidence, one fault, one comparison, resume evidence, and one-layer-to-multi-layer closure.

---

## P2-C07 — Optional Dense -> MSA Continued Pretraining

This is not a core Gate blocker.

Trigger only when a credible dense checkpoint, controlled data, and sufficient budget are available without delaying Phase 3.

Must understand even if not executed:

```text
load dense parameters
-> initialize new Index Q/K
-> preserve Main path
-> warm up Index
-> sparse switch
-> compatible checkpoint/resume
-> compare task/routing/state before and after
```

Do not use a tiny CPT result to claim large-model near-lossless conversion.

## GATE-P2 — Learned-routing Training System

Gate P2 passes only when the course can answer all of the following with observed evidence:

### Explain

- Index Q/K shapes and shared-K design;
- causal BlockMax and no-visible behavior;
- exp-free ranking and local budget semantics;
- ranked versus canonical selection;
- one-layer end-to-end data flow;
- teacher/student construction and KL direction;
- both detach boundaries and parameter ownership;
- warmup feedback loop and switch state;
- why Index still contains an `O(N^2)` term;
- why Phase 2 results are not production sparse-performance evidence.

### Implement

- transparent Index/BlockMax;
- deterministic selection adapter;
- one-layer full MSA forward;
- selected-support KL;
- gradient probes;
- warmup/sparse state machine;
- exact checkpoint/resume integration;
- tiny routing task and metrics;
- multi-layer promotion.

### Diagnose

At minimum distinguish:

- KL decreases but global routing recall does not improve;
- routing improves but LM task degrades;
- no-warmup cold-start failure;
- backbone/Main receives forbidden KL gradients;
- resume repeats or skips warmup;
- selected teacher mass is high while block recall is poor;
- final selection recall is inflated by forced local while learned non-local recall remains poor.

### Required evidence bundle

- C01 hand/causal/shape evidence;
- C02 canonical-selection and Phase 1 compatibility tests;
- C03 one-layer integrated forward and complexity ledger;
- C04 hand KL plus gradient ownership matrix;
- C05 switch/resume trajectory evidence;
- C06 tiny training metrics, one fault, one controlled comparison, and multi-layer closure;
- full repository regression appropriate to the final Phase 2 state.

CPT is optional. Production kernels are outside Gate P2.

## Phase 3 boundary

Phase 2 is complete when learned routing and training semantics are trustworthy, even if transparent PyTorch sparse execution is slow.

The following are intentionally deferred to Phase 3 or later:

- vectorized/padded performance surrogates where needed for kernel bridging;
- Triton/CUDA Index and Main kernels;
- launch/synchronization reduction;
- packed scheduling/workspace planning;
- custom autograd/backend replacement;
- production low-precision and large-`N` benchmarking;
- online-softmax kernel design;
- later reverse metadata / sparse backward scheduling.
