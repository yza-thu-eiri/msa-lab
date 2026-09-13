# Phase 2 Learned-Routing Practice Board — V2.1

## Goal

Build a trustworthy learned-support MSA training system on top of the frozen Phase 1 Main correctness baseline.

Phase 2 is not a production-kernel phase. It answers:

```text
Where does support come from?
How does the router learn?
When may it control Main attention?
How do we prove routing/training behavior is correct and reproducible?
```

The core route is:

```text
P2-C01 Index / causal BlockMax
-> P2-C02 Selection contract
-> P2-C03 one-layer complete MSA
-> FORWARD HALF CLOSED
-> P2-C04 routing KL / gradient ownership
-> P2-C05 warmup / sparse switch / exact resume
-> P2-C06 tiny routing training / diagnostics / multi-layer promotion
-> GATE-P2

post-Gate optional:
P2-C07 Dense -> MSA transfer / CPT
```

The learner owns the central reasoning and participates meaningfully in implementation. Learner-first does not mean blank-page-first; implementation support adapts to the actual concept/tensor/API/integration/domain blocker.

## Current status

| Chapter | Status | Primary question | Core evidence |
|---|---|---|---|
| P2-C01 Index + BlockMax | COMPLETE | How do we cheaply score every visible block? | debug 3/3 + acceptance 16/16 + stable 14/14 |
| P2-C02 Selection Contract | COMPLETE | How do scores become legal Main metadata? | debug 3/3 + acceptance 19/19 + stable 14/14 |
| Foundation Interlude | COMPLETE LEARNING ARTIFACT | Can the learner rebuild and explain the dense model core instead of treating it as a black box? | learner candidate + source comparison + observed differential |
| P2-C03 Full One-layer MSA | COMPLETE | Are Index, Selection, and Main connected correctly? | 2 hand cases + integrated differential + upstream regression |
| Forward-half checkpoint | CLOSED | Is `X -> Index -> Selection -> Main` closed? | learner explanation + integration evidence |
| P2-C04 KL + Ownership | PREPARED — NOT ACTIVE | How does a non-differentiable router receive direct supervision? | hand teacher/student/KL + gradient matrix |
| P2-C05 Warmup + Resume | NOT STARTED | When may routing control Main and can that authority resume exactly? | transition/resume trajectories |
| P2-C06 Tiny Routing Training | NOT STARTED | Does routing actually learn a known remote dependency? | task/routing/state evidence + fault/comparison |
| GATE-P2 | NOT STARTED | Is the learned-routing training system trustworthy? | full core evidence bundle |
| P2-C07 Dense -> MSA Transfer/CPT | POST-GATE OPTIONAL | Can the validated router be added to an existing dense model safely? | conversion/switch/recovery evidence if run |

P2-C01、P2-C02、Foundation dense 学习插曲与 P2-C03 one-layer forward 均已完成；
详见 `FOUNDATION_INTERLUDE_DENSE_REBUILD_TASK.md` 与 C03 完成记录。active dense seed
保持不变，learner candidate 作为透明学习实现保留。当前已标记
`FORWARD HALF CLOSED`；P2-C04 prepared 但未激活，C05+ 继续 inactive。

## Course-design rules for Phase 2

Use `docs/course_context/LEARNER_CURRICULUM_PROFILE.md` and `docs/learning/COACHING_PROTOCOL.md` as the teaching baseline.

For each chapter consider together:

- technical correctness/completeness;
- dependency order and explanation logic;
- conceptual difficulty;
- mathematics-to-tensor difficulty;
- PyTorch/API implementation difficulty;
- codebase-integration difficulty;
- new tool/domain difficulty;
- evidence/failure diagnosis;
- current engineering/performance scope;
- long-term readability of learned code.

Do not turn a helper/API into a chapter merely because it is unfamiliar. Do not force the learner to start from a blank file when the implementation search space is the actual blocker.

### Typical chapter flow

Use this as a flexible pattern, not a mechanical template:

```text
why this chapter exists
-> what stays / what changes
-> current slice of the whole MSA flow
-> simplest useful case
-> tensor semantics / formal contract
-> implementation mapping with adaptive support
-> narrow evidence
-> edge/failure cases as needed
-> reconnect to whole Phase 2 flow
```

### Learning-oriented comments

After an important implementation checkpoint, the learner may perform a short annotation pass. High-value comments explain math/tensor/API correspondence; avoid comments that merely restate syntax.

### Phase 2 API notes

Add only actually learned/reused implementation knowledge to:

```text
docs/learning/PYTORCH_PHASE2_NOTES.md
```

## Difficulty map

This is a design signal, not a grading scale.

| Chapter | Concept | Implementation | New tool/domain | Main teaching risk |
|---|---:|---:|---:|---|
| C01 | medium | medium | low | algorithm understood but API composition missing |
| C02 | medium-low | medium | low | too many edge contracts introduced at once |
| C03 | medium | high | medium | repository integration mistaken for theory failure |
| C04 | high | high | medium | math + tensor + autograd ownership overloaded together |
| C05 | medium | high | high | checkpoint/resume becomes a new domain like P1 Profiler |
| C06 | medium | high | high | metrics/training machinery becomes a catalog rather than diagnosis |
| C07 | medium-low | medium-high | medium | optional transfer work accidentally becomes a core blocker |

Teaching support should become stronger where implementation/domain difficulty rises even if the core concept is understood.

## Phase-wide teaching fixture

Use one tiny hand-computable fixture across C01-C04 when practical so the same system grows through the forward/loss path.

Finalize exact values when C01 starts. A likely scale is approximately:

```text
B = 1
N = single-digit or very small
Hq/Hkv/G = small but nontrivial GQA
Bk = small block size
k = 1-2 selected blocks initially
didx = very small
```

The fixture must support manual inspection of:

```text
token scores
-> block scores
-> ranked/canonical selection
-> effective Main support
-> teacher/student probabilities
-> KL
```

Use separate boundary fixtures where they are clearer; the shared fixture is a continuity aid, not a constraint.

## Fixed notation

| Symbol | Meaning |
|---|---|
| `B` | batch size |
| `N` | causal sequence length |
| `Hq` | Main query-head count |
| `Hkv` | KV-head count and Index group count |
| `G = Hq/Hkv` | Main Q heads per KV group |
| `D` | Main head dimension |
| `didx` | Index head dimension |
| `Bk` | key-block size |
| `Nb = ceil(N/Bk)` | key-block count |
| `k` | total selected-block budget including current local block |

Core Index shapes:

```text
x_attn  [B,N,dmodel]
Qidx    [B,N,Hkv,didx]
Kidx    [B,N,1,didx]
Sidx    [B,N,Hkv,N]
Midx    [B,N,Hkv,Nb]
```

Canonical selection:

```text
block_ids   [B,N,Hkv,k]
valid_count [B,N,Hkv]
```

---

# P2-C01 — Index Branch + Causal BlockMax

**状态：COMPLETE。** learner 已完成 exact score、causal visibility 与 BlockMax；debug 3/3、acceptance 16/16、stable regression 14/14，且 compileall 通过。

## Chapter question

> Phase 1 can execute fixed support. How can every query/GQA group cheaply scan the causal history and assign relevance to key blocks?

## What stays / what changes

Stays:

- Phase 1 Main/support semantics remain unchanged;
- GQA `Hq/Hkv/G` understanding is reused;
- causal visibility still defines which past tokens are legal.

Changes:

- support is no longer externally fixed;
- a low-dimensional Index branch creates block relevance scores.

## Whole data flow

```text
x_attn [B,N,dmodel]
-> final-interface detach boundary
-> Wq_idx / Wk_idx
-> Qidx [B,N,Hkv,didx]
   Kidx [B,N,1,didx]
-> token relevance Sidx [B,N,Hkv,N]
-> causal visibility
-> block-local maximum over visible tokens
-> Midx [B,N,Hkv,Nb]
-> C02 selection consumer
```

The `stopgrad(x_attn)` fact is part of the final interface, but its full gradient-ownership rationale is deferred to C04.

## Concept progression

1. Why use a separate low-dimensional Index instead of Main Q/K?
2. One Index Q head per KV group and one shared Index K head.
3. Compute scaled token relevance.
4. Apply causal visibility.
5. Convert token relevance to block relevance with BlockMax.
6. A block with no visible token receives `-inf`.
7. Index still contains an `O(N^2)` scan, but with a smaller coefficient.

Block mean may be used only as a teaching counterexample; BlockMax is the target path.

## Implementation-readiness check

Before asking for a blank-page attempt, determine whether the learner can map the concept to operations such as:

```text
projection -> semantic reshape
Q/K score construction
causal metadata/mask
N -> block axis decomposition
max reduction
```

If the algorithm is understood but a PyTorch operation is unknown, teach a minimal local example and let the learner compose it into the Reference. Do not require `einsum` or another unfamiliar compact API merely for elegance.

Transparent loops/reshapes are acceptable when they preserve clear semantics.

## Core implementation

Create a transparent PyTorch Index/BlockMax Reference only. Do not implement Top-k in C01.

Prefer semantic intermediate names. Key comments should explain shape/axis/mathematical meaning where helpful.

## Narrow evidence

At minimum:

1. shared teaching fixture hand calculation;
2. one block with a strong token among weak tokens;
3. current partial block with only causal prefix visible;
4. future-only/no-visible block -> `-inf`;
5. two Index Q groups with shared Kidx;
6. output shape/device/dtype contract.

## Exit

Learner can:

- draw `x -> Qidx/Kidx -> token score -> BlockMax -> Midx`;
- hand-compute one tiny case;
- explain why Kidx is shared and why future-only blocks are `-inf`;
- map the core math to the implemented tensor operations/comments;
- pass C01 acceptance/regression.

## Delivery to C02

```text
Midx
+ visible-block semantics
+ deterministic shape contract
+ tiny complexity ledger
```

---

# P2-C02 — Top-k + Current Local + Canonical Selection

**状态：COMPLETE。** learner 已参与 semantic decomposition、完成 Reference，且 narrow
debug、acceptance、上游 regression 与 stable regression 均已通过。下方内容保留为
该章节的课程设计与完成合同。

## Chapter question

> How do block relevance scores become deterministic, fixed-budget metadata that the frozen Phase 1 support/Main contract can consume?

## What stays / what changes

Stays:

- C01 owns relevance scoring;
- Phase 1 owns effective support/Main execution.

Changes:

- C02 converts scores into legal selection metadata.

Keep visible:

```text
ranking
!= selection semantics
!= canonical Main storage
```

## Whole data flow

```text
Midx
-> ordinary ranked visible Top-k candidates
-> guarantee current local block exactly once
-> enforce total budget k
-> canonicalize valid IDs
-> sort valid IDs ascending
-> pad tail with -1
-> valid_count
-> Phase 1 support contract
-> Main
```

## Concept progression

Start with the ordinary case before boundary rules:

1. rank visible block scores; softmax is unnecessary because ranking is exp-free;
2. select top candidates;
3. explain why current local must be guaranteed;
4. local occupies one slot inside total `k`, not an extra `k+1` slot;
5. distinguish ranked diagnostic order from canonical execution/storage order;
6. then add early-query/fewer-visible-blocks, ties, padding, and future-block edge cases.

## Canonical contract

```text
block_ids   [B,N,Hkv,k]
valid_count [B,N,Hkv]
```

Rules:

- valid IDs are distinct and visible;
- current local appears exactly once;
- total valid count never exceeds `k`;
- canonical valid IDs are ascending;
- `-1` is tail padding only;
- `valid_count` agrees with the valid prefix;
- deterministic tie behavior is documented/tested.

Ranked IDs/scores may be retained for diagnostics but are not Main's semantic storage contract.

## Implementation support

C02 should not become a `topk/sort/gather` API lesson. If an unfamiliar operation blocks progress, teach the minimum isolated syntax and return to the selection contract.

## Narrow evidence

Use the shared teaching fixture plus boundary cases:

- ordinary Top-k;
- `k=1`;
- local already ranked;
- local absent and must occupy/replace a slot;
- fewer visible blocks than `k`;
- ties;
- future-only `-inf` blocks;
- no duplicate local insertion;
- exact `valid_count`/padding;
- round-trip through frozen Phase 1 support validation.

## Official/public shadow — lightweight first touch

After local semantics are stable, compare the local routing representation with the relevant MiniMax paper/public API/test convention at a semantic level: max score -> Top-k -> sparse IDs, including canonical/`-1` behavior when public evidence supports it.

Do not study production kernels here.

## Exit

Learner can explain:

- why ranking order is not Main storage semantics;
- why local belongs inside the total budget;
- why canonicalization is a representation/contract adapter rather than a second routing algorithm;
- how C02 output becomes Phase 1 support input.

Observed evidence：

```text
focused debug: 3/3 passed
P2-C02 acceptance: 19/19 passed
P2-C01 debug regression: 3/3 passed
P2-C01 acceptance regression: 16/16 passed
compileall src: passed
stable regression: 14/14 passed
frozen source/evidence audit: passed
```

## Delivery to C03

```text
canonical block_ids / valid_count
+ ranked diagnostics
+ local invariant
+ Phase 1 compatibility evidence
```

---

# P2-C03 — One-layer Complete MSA Forward + Complexity

Completed review, production mapping and C04 bridge：

```text
docs/learning/P2_C03_CLOSURE_AND_C04_BRIDGE.md
```

## Chapter question

> If Index, Selection, and fixed-support Main are individually correct, are they connected correctly inside one attention layer?

## New difficulty: repository integration

C03 has relatively little new attention mathematics but a higher codebase-integration burden.

Before editing, make the relevant repository path explicit, approximately:

```text
Tiny model
-> Transformer block
-> GQA attention module
-> Main/backend boundary
```

Identify where Index parameters live, where selection is produced, where frozen Phase 1 Main is consumed, and which intermediates must later be exposed for KL/diagnostics.

Do not make the learner rediscover the repository architecture blindly.

## Whole data flow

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

## Integration progression

1. establish module/interface map;
2. integrate one layer with fixed legal selection as a control;
3. verify Main output/LSE/intermediates;
4. replace fixed selection with real C01+C02 output;
5. isolate any failure to Index, Selection, or Main rather than treating the layer as opaque;
6. retain the minimal state needed by C04 without over-designing the future training loop.

Do not modify frozen Phase 1 Main merely to make integration shorter.

## Complexity ledger

Core conceptual ledger:

```text
Index term ~ Hkv * didx * N^2
Main term  ~ 4 * Hq * D * N * k * Bk
```

Reason about how `N`, `didx`, `k`, and `Bk` shift the balance.

The ledger deliberately excludes metadata/Top-k/KL/Python launch/control overhead. It is algorithmic accounting, not Phase 2 performance evidence.

## Narrow evidence

- fixed-selection one-layer control;
- all-visible/maximal legal support sanity where useful;
- real Index -> Selection path;
- output/LSE contract;
- intermediate state availability for C04;
- at least two tiny parameter configurations for the complexity split;
- upstream C01/C02/frozen Main regression.

## Exit

Learner can draw the one-layer system, identify every major tensor consumer, explain where integration lives in the codebase, reproduce the complexity ledger, and localize a failure to Index/Selection/Main.

## Forward-half checkpoint

After C03 explicitly mark:

```text
FORWARD HALF CLOSED

X
-> Index
-> Selection
-> Phase 1 Main
-> O/LSE
```

At this point the router can control forward execution but still has no complete learned-routing supervision/control-state training system.

The second half asks:

```text
How does Index learn?
When may it control Main?
How do we prove it actually learned?
```

## Delivery to C04

- one-layer MSA forward;
- selected support and Index logits/state;
- Main state needed to construct teacher probabilities;
- explicit parameter-family ownership map.

---

# P2-C04 — Routing KL + Gradient Ownership

## Chapter question

> Top-k selection is non-differentiable. How do Index Q/K receive direct routing supervision without letting the auxiliary loss update the wrong system?

This is the main mathematics-to-code chapter of Phase 2. Do not front-load all formulas, detach rules, and probes at once.

## Whole loss/ownership flow

```text
selected/full causal support
├-> Main per-Q-head probabilities
│    -> group probability average
│    -> detached teacher
│
└-> Index logits
     -> student probability

teacher || student
-> routing KL
-> Index Q/K

LM loss
-> backbone + Main
```

## C04-A — Why an auxiliary routing signal exists

Establish first:

```text
Top-k is non-differentiable
-> final LM path cannot directly differentiate through discrete block selection
-> Index therefore needs an explicit teacher/student routing objective
```

Do not begin with the full KL formula.

## C04-B — Construct teacher and student

Use the shared teaching fixture.

Teacher contract:

1. Main Q-head probabilities are normalized per head over the relevant support;
2. probabilities are then averaged across the `G` Main Q heads belonging to one Hkv group;
3. **do not average logits before softmax**.

Student contract:

- Index logits over the same effective support are normalized along the key/support axis for the Hkv group.

Implement/verify teacher/student first before adding KL/ownership complexity.

LSE is recalled only if needed to reconstruct/reuse Main normalization state.

## C04-C — KL and reduction

Direction:

```text
D_KL(stopgrad(P_teacher) || P_idx)
```

Reduction contract:

```text
KL per (batch, query, Hkv-group)
-> mask invalid/no-support rows
-> mean over valid rows
```

Do not weight rows by selected-token count unless the course contract is explicitly changed.

Total training loss:

```text
loss = lm_loss + lambda_kl * kl_loss
```

`lambda_kl`, KL support mode, and reduction are explicit configuration/metric state.

Perform one tiny hand calculation of Main per-head probabilities -> group teacher -> Index student -> KL.

## C04-D — Selected-support and full-support forms

Selected-support KL is the sparse-mode form.

Before C05, transfer the same teacher/student machinery to full causal support so warmup does not introduce a new loss concept unexpectedly.

Understand the selected-support blind spot: important blocks that are never selected are not directly supervised by selected-support KL. Record this as a known limitation/innovation surface; do not redesign the training algorithm during the core chapter.

## C04-E — Gradient ownership and detach boundaries

Final intended ownership:

| Parameter family | LM | Routing KL |
|---|---:|---:|
| Backbone | update | detached through Index input / teacher path |
| Main Q/K/V/O | update | teacher detached |
| Index Q/K | no direct final-path LM update | update |
| selection metadata | non-diff | non-diff |

Now explain why:

- teacher probabilities are detached;
- Index input is detached from the residual stream/backbone;
- discrete selection remains non-differentiable.

## C04-F — Mandatory probes

Use controlled probes rather than code inspection alone:

- correct teacher detach vs removed detach;
- correct Index-input detach vs removed detach;
- `lambda_kl = 0` vs enabled;
- fixed selection when useful to isolate ownership.

Inspect actual gradient norms and/or parameter deltas.

## Implementation mode

Progress as:

```text
math step
-> current tensors/shapes
-> desired tensor
-> required PyTorch operation/API
-> learner code
-> narrow verification
```

Do not demand a monolithic blank-page loss implementation if the learner is blocked by unfamiliar autograd/tensor APIs.

## Exit

Learner can:

- explain why Index needs auxiliary supervision;
- construct teacher/student correctly;
- distinguish probability-average from logit-average;
- compute the tiny KL example;
- state reduction/lambda/support-mode contracts;
- explain both detach boundaries and parameter ownership;
- prove ownership with observed gradients/parameter deltas;
- produce both selected-support and full-support routing supervision needed by C05.

## Delivery to C05

```text
routing-KL interface
selected/full support modes
lambda/reduction config
ownership evidence
basic grad metrics
```

---

# P2-C05 — Warmup / Sparse Switch / Exact Resume

## Chapter question

> Why can a mathematically correct sparse path fail from step zero, and how do we make routing authority a recoverable training state rather than scattered conditionals?

This chapter introduces a new engineering domain. Treat checkpoint/resume as a system to learn, not as a list of fields/APIs to memorize.

## C05-A — Warmup intuition first

Start only from the failure loop:

```text
random Index
-> poor block selection
-> Main sees poor context
-> teacher/LM trajectory becomes poor
-> router receives a moving/poor training target
```

Therefore:

```text
WARMUP_FULL
Main: full causal
Index: full-support routing KL
selection: diagnostic only
        |
 exact threshold
        v
SPARSE_TOPK
Main: C02 selection controls support
Index: selected-support routing KL
```

Warmup is about initialization/control authority; it does not remove the need for routing supervision.

## C05-B — Minimal state machine

Before checkpoint code, implement/reason about only the minimum behavioral state, for example:

```text
mode
global_update_step
switch_threshold
```

Clarify micro-step vs optimizer/global update step before choosing the authoritative transition counter.

Verify immediately-before and immediately-after switch behavior.

## C05-C — Inspect existing resume infrastructure

Before writing new checkpoint machinery, open the repository's existing seed/resume path and establish:

```text
what state already exists?
what behavior is already reproducible?
what new Phase 2 state is missing?
```

This chapter should teach maintenance/extension of an existing training system, not construction of an unnecessary parallel framework.

If optimizer/checkpoint/RNG/data-cursor concepts are unfamiliar, use a minimal domain ramp before integration.

## C05-D — Phase 2 state delta and exact resume

Checkpoint/resume must preserve at least:

```text
mode
global_update_step
processed_tokens
switch_threshold
model state
optimizer state
scheduler state
RNG state
data cursor
metrics resume marker
```

The exact representation should reuse repository conventions where possible.

The essential semantic requirement is:

> Resume produces the same next training behavior/data identity and neither repeats nor skips the warmup->sparse transition.

## C05-E — Evidence and fault

Required trajectories:

- immediately before switch;
- immediately after switch;
- checkpoint/resume before switch;
- checkpoint/resume after switch;
- support/KL-mode markers proving the correct path ran;
- one controlled missing/wrong mode/threshold/resume-state fault that produces interpretable divergence.

Do not add every conceivable checkpoint feature merely for completeness.

## Learning-oriented comments

Key state-machine/checkpoint comments should explain **behavioral meaning**, e.g. why a field determines whether Main is full or sparse, rather than restating serialization syntax.

## Exit

Learner can:

- explain the cold-router feedback problem;
- represent warmup/sparse authority as an explicit state machine;
- identify the authoritative transition counter;
- explain which existing checkpoint state was reused and which Phase 2 state was added;
- show exact before/after resume evidence without repeated/skipped warmup.

## Delivery to C06

```text
reliable one-layer training-mode interface
exact resume assertions
mode/switch markers
routing loss mode
one-layer path ready for repeated tiny experiments
```

---

# P2-C06 — Tiny Routing Training + Diagnostics + Multi-layer Promotion

## Chapter question

> Does the router actually learn to find a known remote dependency, or is the training loop merely running?

C06 is an experiment/diagnosis chapter. Metrics are tools for answering questions, not a catalog to implement upfront.

## C06-A — Synthetic task and oracle first

Use a tiny sequence containing both local next-token structure and a known remote key/value dependency:

```text
local structure
-> distractor blocks
-> remote [key,value] block
-> more distractors
-> query near sequence end
-> target = stored value
```

Dataset contract:

- retain the oracle remote block label;
- train/validation RNG streams are disjoint;
- begin with exactly one matching remote key;
- distractors initially do not contain an accidental match;
- validate the generator/oracle before model training.

## C06-B — Tiny overfit sanity

Before a longer run, prove the data/model/training wiring can learn a tiny controlled sample/batch under an interpretable configuration.

The goal is not a benchmark; it is to eliminate basic data/optimizer/integration failures before routing diagnosis.

## C06-C — Single-layer short training with a minimal metric spine

Start with only enough evidence to answer the first-order questions:

- LM loss — is the task objective changing?
- retrieval-target accuracy — is the intended remote task being solved?
- learned non-local recall — is Index itself finding the remote block without forced-local credit?
- selected teacher mass — does selected support contain Main-important probability mass?
- Index gradient and/or parameter delta — is the router actually updating?
- current warmup/sparse mode — which behavior is active?

Do not implement every metric in the full catalog before the first run.

## C06-D — Diagnostic ladder

If behavior is unclear, diagnose in order:

```text
loss/accuracy not improving
-> optimizer step / parameter delta
-> gradient ownership
-> mode / switch / resume
-> learned routing recall / teacher mass
-> Main correctness
-> data learnability
```

Only then unlock the next useful metric/view, such as:

- low-frequency dense Main diagnostic oracle;
- final selection recall;
- local inclusion;
- effective support size;
- Index/Main entropy;
- score recall;
- kth margin.

The metric chosen must answer a concrete question.

## C06-E — Controlled evidence

Run at least:

1. one deliberate fault that produces an interpretable failure;
2. one controlled comparison with a written hypothesis before execution.

Reasonable candidates:

- warmup vs step-zero sparse;
- correct detach vs a controlled ownership fault;
- learned routing vs budget-matched fixed/random selection;
- BlockMax vs a pedagogical block-mean comparison if useful.

Do not run a large ablation grid.

## C06-F — Multi-layer promotion

Only after single-layer training is interpretable:

```text
single-layer closure
-> all intended layers receive independent Index parameters
-> per-layer routing diagnostics where useful
-> previous single-layer semantic/regression contracts remain valid
```

Do not change selection/KL/state semantics during promotion.

## C06-G — Reproducibility manifest

For the key Gate run retain a compact manifest containing at least:

```text
model/task config
seed(s)
block/k/didx settings
lambda_kl + KL support/reduction mode
warmup/switch settings
checkpoint/resume identity if used
key task/routing metrics
```

This is enough to reproduce/interpret the experiment without building a heavyweight experiment platform.

## Exit

Learner can:

- prove the optimizer/router really update;
- distinguish task success from routing success;
- explain why forced local can inflate naive final recall;
- diagnose one controlled failure using the agreed order;
- survive warmup -> sparse -> resume;
- interpret the minimum metrics without depending on a dashboard full of unexplained numbers;
- promote from one layer to multiple layers without semantic drift;
- retain a reproducible run manifest.

## Delivery to Gate P2

```text
tiny task/training evidence
routing metrics
ownership evidence
resume evidence
one fault
one controlled comparison
multi-layer closure
run manifest
```

---

# GATE-P2 — Learned-Routing Training System

Gate P2 passes when core learned-routing/training semantics are trustworthy. It does **not** require a fast sparse kernel or C07 CPT.

## Explain

The learner can explain:

- Index Q/K shapes, shared Kidx design, token score, causal BlockMax;
- why Index retains an `O(N^2)` term;
- ordinary Top-k, forced-local budget semantics, ranked vs canonical IDs;
- `selection -> effective support -> Main execution` boundary;
- one-layer `X -> Index -> Selection -> Main -> O/LSE` closure;
- why a discrete router needs explicit routing supervision;
- Main teacher vs Index student and probability-average vs logit-average;
- KL direction, valid-row reduction, `lambda_kl`, selected/full support modes;
- both detach boundaries and parameter ownership;
- warmup feedback loop, sparse switch, exact resume;
- difference between task success, routing success, and training-mechanics success;
- why transparent Phase 2 timing is not production performance evidence.

## Implement/validate

Core implementation/evidence includes:

- transparent Index/BlockMax;
- deterministic selection adapter;
- one-layer MSA integration;
- selected/full-support routing KL;
- gradient ownership probes;
- warmup/sparse state machine;
- exact checkpoint/resume integration;
- synthetic routing task/oracle;
- progressive routing/task/training diagnostics;
- one controlled fault and one controlled comparison;
- multi-layer promotion;
- compact reproducibility manifest.

## Diagnose

At minimum distinguish cases such as:

- KL improves but learned global/non-local routing recall does not;
- routing improves while task quality degrades;
- step-zero sparse cold-start failure;
- backbone/Main receives forbidden routing-KL gradients;
- resume repeats/skips the transition;
- selected teacher mass is high while block recall remains poor;
- final selection recall is inflated by forced local while learned non-local recall is poor.

## Lightweight official/paper shadow

Before final Gate closure, compare local routing semantics with the relevant MiniMax paper/public implementation evidence for:

```text
Index/block max
-> Top-k
-> sparse/canonical IDs
-> public padding/order conventions where observable
```

This is a semantic shadow, not a production-kernel reading exercise.

## Required evidence bundle

- C01 hand/causal/shape evidence;
- C02 canonical-selection and Phase 1 compatibility evidence;
- C03 one-layer integrated forward + complexity ledger;
- C04 hand teacher/student/KL + reduction + gradient ownership matrix;
- C05 switch/resume trajectories;
- C06 task/routing/state metrics + fault + comparison + multi-layer closure + manifest;
- official/paper routing shadow;
- full repository regression appropriate to the final Phase 2 state.

## Phase 3 boundary

Phase 2 is complete when learned routing/training semantics are trustworthy even if transparent PyTorch sparse execution is slow.

Deferred to Phase 3/later:

- vectorized/padded performance surrogates where useful as kernel bridges;
- Triton/CUDA Index/Main kernels;
- launch/synchronization reduction;
- packed scheduling/workspace planning;
- custom autograd/backend replacement;
- production low-precision/large-N benchmarking;
- online-softmax kernel design;
- reverse metadata/sparse backward scheduling;
- multi-CTA/hierarchical combine.

---

# P2-C07 — Post-Gate Optional Dense -> MSA Transfer / CPT

## Role

C07 is **not unfinished core Phase 2**. It is a transfer/application exercise performed only after Gate P2 when it is informative.

Core question:

> Can the validated learned-routing machinery be attached to an existing dense model so that a new randomly initialized Index learns before receiving sparse control, while preserving as much existing dense capability as possible?

## Why it matters

The core route proves the MSA training mechanism from a controlled setting. C07 tests a more realistic architecture-transition pattern:

```text
existing dense capability
+ new router module
-> bootstrap router safely
-> grant control later
```

This pattern transfers beyond MSA to routers, MoE/expert additions, retrieval modules, adapters, and other staged architectural changes.

## Trigger criteria

Run the experiment only if there is a credible dense checkpoint, controlled data/task, and enough compute/time that the result will be interpretable without delaying Phase 3.

If those conditions are poor, understand/document the conversion pipeline and defer the full experiment.

## Suggested progression if executed

1. load dense checkpoint;
2. add/init Index Q/K;
3. verify that adding Index while Main remains full does not materially change the dense forward/task behavior;
4. warm up Index using the already validated full-support supervision;
5. verify routing improves while dense Main capability remains stable enough;
6. switch to sparse control;
7. measure the immediate task/loss change, routing quality, and selected teacher mass;
8. continue training and measure whether degradation recovers;
9. retain compatible checkpoint/resume state and manifest.

## Evidence questions

- Is dense behavior preserved before sparse control?
- Does Index learn during warmup without needing to corrupt Main/backbone through the auxiliary path?
- What happens at the exact full->sparse switch?
- If there is a loss/task-quality jump, does continued training recover?
- Are routing metrics consistent with the observed task change?

Do not use a tiny CPT experiment to claim near-lossless large-model conversion.

## Optional real-text sanity

A small real-text smoke may be performed after Gate P2 when useful. It is enrichment only and never replaces the synthetic routing Oracle.
