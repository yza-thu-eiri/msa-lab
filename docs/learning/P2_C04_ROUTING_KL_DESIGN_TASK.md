# P2-C04 — Routing KL + Gradient Ownership｜Codex Design Task

## Status

```text
phase: P2
chapter: C04
mode: local Codex code-design learning
webpage theory: complete enough to begin code design
C03 forward: closed / do not redesign without a concrete regression
C05 warmup/resume: out of scope
P3+ production kernels: out of scope
```

This task is the first chapter that explicitly uses:

```text
docs/learning/CODE_DESIGN_REHEARSAL_PROTOCOL.md
```

Codex must follow that coarse-to-fine workflow unless the learner explicitly asks for a direct implementation.

---

## 1. Chapter question

C03 already proves that Index -> Selection can control the sparse Main forward.

C04 asks:

> Top-k/block IDs are discrete. How do `q_idx_proj/k_idx_proj` receive a direct routing-learning signal, while the routing auxiliary loss is prevented from updating Main or the shared backbone?

C04 is primarily a code-design, Tensor-contract, and autograd-ownership chapter. The mathematical rationale has already been discussed on the webpage; do not restart from a full KL lecture unless a new conceptual blocker appears.

---

## 2. Frozen inputs / do not redesign

Treat these semantics as already established:

```text
P2-C01:
Qidx/Kidx
-> token score
-> causal visibility
-> BlockMax / Midx

P2-C02:
Midx
-> Top-k + current-local
-> canonical block_ids / valid_count

P2-C03:
x_attn
├-> Main Q/K/V
└-> stopgrad(x_attn) -> Index -> C01 -> C02 -> block_ids
                                                  ↓
                                       frozen Phase 1 Main
                                                  ↓
                                              O/LSE -> Wo
```

Frozen correctness References must remain correctness Oracles unless a real C04 contract issue proves they need reopening:

```text
src/msa_lab/contracts/support.py
src/msa_lab/reference/gathered_sparse.py
src/msa_lab/reference/gathered_sparse_backward.py
src/msa_lab/reference/index_blockmax.py        # C01 semantics frozen
src/msa_lab/reference/selection.py             # C02 semantics frozen
src/msa_lab/model/msa_attention.py             # C03 forward contract closed
```

Do not refactor the Phase-1 triple-loop sparse Reference for aesthetics or performance in C04. It is intentionally transparent Oracle code. Mature execution replacement belongs to later performance/kernel phases.

---

## 3. Theory contract already agreed on the webpage

Use the following as design input.

### 3.1 Why an auxiliary routing objective exists

The final LM path contains discrete selection:

```text
Index score -> BlockMax -> Top-k/block_ids -> Main -> LM loss
```

The discrete selection path does not provide the continuous gradient needed to train Index Q/K directly. C04 therefore adds a teacher/student routing objective.

### 3.2 Student

For one `(batch, query, Hkv router)` row:

```text
Index token-level score
-> restrict to the same effective selected-token support used by Main
-> softmax over all legal selected tokens of that row
-> P_idx
```

Do not use `Midx`/BlockMax scores as the KL student. The supervision is token-level.

### 3.3 Teacher

For the same effective support:

```text
Main selected-token score for each Q head
-> softmax independently for each Q head over all selected tokens
-> reshape/group Hq = Hkv * G
-> mean probabilities over the G Q heads in each Hkv group
-> P_teacher
```

The order is mandatory:

```text
mean(softmax(Main logits per Q head))
```

not:

```text
softmax(mean(Main logits across heads))
```

Reason: raw logits from different Q heads do not form one shared score coordinate system. Probability is the common attention-mass semantic space in which GQA heads can be aggregated coherently.

### 3.4 Same support

Teacher and student must be defined on exactly the same effective token support.

Existing support semantics already handle:

- selected block expansion;
- `-1` padding;
- sequence boundary;
- causal visibility;
- non-empty row requirement.

Prefer reusing the existing support contract instead of creating a second interpretation of `block_ids`.

### 3.5 KL direction

Use forward KL:

```text
D_KL(stopgrad(P_teacher) || P_idx)
```

For detached teacher and student logits `z_idx`, the local correction signal is:

```text
d KL / d z_idx = P_idx - P_teacher
```

Interpretation:

- student probability too high -> push that Index score down;
- student probability too low -> push that Index score up.

### 3.6 Reduction

KL itself sums over the token/support probability axis.

Then:

```text
one KL scalar per (batch, query, Hkv-group)
-> mean over valid rows
-> routing_kl scalar
```

Do not add another division by selected-token count.

### 3.7 Lambda

Later total training loss may use:

```text
loss = lm_loss + lambda_kl * routing_kl
```

`lambda_kl` is a training hyperparameter controlling routing-update strength. Do not introduce adaptive-lambda research machinery in C04.

### 3.8 Gradient ownership

Two stop-gradient boundaries have different jobs:

```text
P_teacher.detach()
-> routing KL must not update Main teacher parameters

x_idx = x_attn.detach()
-> routing KL must not flow through Index into the shared backbone
```

The Index projection parameters themselves must remain differentiable:

```text
q_idx_proj / k_idx_proj <- routing KL update
```

Final intended ownership:

| Parameter family | LM loss | routing KL |
|---|---:|---:|
| shared backbone / producer of `x_attn` | update | no update |
| Main Q/K/V/O | update | no update |
| Index Q/K projections | no useful gradient through discrete final selection | update |
| selection metadata | non-differentiable | non-differentiable |

### 3.9 Selected-support limitation

Selected-support KL can only teach inside the currently selected support. It cannot directly tell the router that an important unselected block was missed.

Record this blind spot; do not solve it inside C04.

C05 owns warmup/sparse-switch behavior. C04 may provide a compatible full-support form/interface for C05, but must not implement the C05 state machine or resume logic.

---

## 4. Mandatory architecture-to-code design process

Do not begin by creating `routing_kl.py` or editing `msa_attention.py` immediately.

Proceed through the following checkpoints with the learner.

### Design checkpoint A — System placement

First inspect the current repository and answer:

1. Where should routing supervision logically live relative to `CausalMSAAttention`?
2. Which existing code produces Main Q/K, Index Q/K, selection metadata, and effective support?
3. Which existing tensors are currently local-only and which are already public outputs?
4. Which C04 computations can be derived from existing state, and which require recomputation?
5. Which frozen module should **not** be modified merely to expose an internal tensor?

Output only a module-level map. Do not write implementation yet.

### Design checkpoint B — Tensor / consumer ledger

Build a compact ledger for the candidate C04 path. At minimum consider:

```text
x_attn
Main q/k
q_idx/k_idx
block_ids
support mask or selected token IDs
Main selected logits/probabilities
Index selected logits/probabilities
teacher probability
student probability
row KL
routing_kl
```

For each state record:

```text
shape / axes
producer
consumer
autograd ownership
lifetime
whether it crosses a module boundary
```

Do not decide public API before this ledger is understood.

### Design checkpoint C — Interface alternatives

Compare at least the following design choices rather than assuming one immediately:

1. a C04 pure Reference/helper consuming projected tensors + support;
2. an internal training-state object/output from `CausalMSAAttention`;
3. minimal recomputation outside the frozen Main Reference;
4. modifying a frozen Reference to expose score/probability (default bias: avoid unless justified).

Discuss trade-offs:

- semantic clarity;
- graph lifetime;
- duplicate compute;
- coupling to frozen code;
- selected/full-support reuse;
- future replacement by production backend.

The learner must confirm the chosen boundary before implementation.

### Design checkpoint D — Semantic step decomposition

Only after the interface is chosen, derive the small set of semantic steps/functions required.

Avoid one-function-per-line decomposition. Candidate responsibilities may include:

```text
construct/recover effective support
construct Main teacher distribution
construct Index student distribution
compute KL + valid-row reduction
assemble optional routing training state
```

Exact function/file boundaries are to be jointly designed locally, not pre-declared by this task card.

### Design checkpoint E — Implementation

Use the local loop:

```text
semantic step
-> current tensors/shapes
-> desired tensor
-> required PyTorch operation
-> learner writes core code
-> narrow verification
```

Codex may directly help with mechanical fixture/test/config plumbing when that is not the learning target.

### Design checkpoint F — Integration

After standalone teacher/student/KL behavior is correct, integrate the minimum needed C04 path into the existing one-layer MSA/training surface.

Do not introduce C05 warmup/resume state here.

### Design checkpoint G — Evidence

Use mechanism-level evidence before broad training.

Required evidence categories:

1. hand-computable teacher/student/KL fixture;
2. GQA probability-average fixture;
3. same-support / causal/padding correctness;
4. KL direction/reduction sanity;
5. gradient ownership probe;
6. controlled detach faults;
7. `lambda_kl = 0` or equivalent no-routing-loss control;
8. upstream C01/C02/C03/Phase-1 regression.

---

## 5. Mandatory gradient probes

Do not infer ownership only by reading `.detach()` calls.

Observe gradients or parameter deltas.

### Correct path

Expected routing-KL ownership:

```text
Main params:        no routing-KL grad
shared backbone:    no routing-KL grad
Index q/k params:   non-zero routing-KL grad
```

### Fault A — teacher detach removed

Demonstrate that Main Q/K becomes eligible for routing-KL gradient.

### Fault B — Index-input detach removed

Demonstrate that routing-KL gradient can reach the producer/backbone through `x_attn`.

Fault injection belongs in debug/evidence code, not the production/reference contract.

---

## 6. Selected vs full support in C04

Core normal form:

```text
selected-support routing KL
```

Before handoff to C05, the teacher/student design should be reusable on full causal support without inventing a second loss definition.

Do not turn full-support Main into the normal sparse-training path in C04. It exists to make the loss semantics/support mode reusable for warmup/diagnostic work in C05.

---

## 7. Likely code surfaces — planning only

These are likely areas, not instructions to create all of them immediately:

```text
src/msa_lab/model/msa_attention.py
    minimal C04 integration / state ownership if justified

src/msa_lab/reference/<routing-kl-related module>.py
    transparent teacher/student/KL Reference if the design selects this boundary

learning_debug/phase2/test_p2_c04_*.py
    hand cases + gradient/fault probes

learning_tasks/phase2/test_p2_c04_*.py
    independent acceptance contract when appropriate

src/msa_lab/config.py or training config surface
    lambda/support-mode only after standalone C04 semantics are correct
```

Do not create config/trainer machinery as the first step.

---

## 8. Explicit non-goals

C04 must not become:

- a rewrite/optimization of the triple-loop Phase-1 sparse Reference;
- a Triton/CUDA exercise;
- C05 warmup/switch/resume implementation;
- a full continuous-training experiment;
- adaptive lambda research;
- backbone joint-training research;
- production metadata/CSR/work scheduling;
- a broad refactor of model/trainer/config just for aesthetics.

---

## 9. Exit criteria

C04 is complete only when the learner can connect all of these:

```text
non-differentiable selection
-> need routing supervision
-> same-support Main teacher / Index student
-> per-Q-head softmax
-> GQA probability mean
-> forward KL
-> student - teacher logit gradient
-> valid-row reduction
-> lambda role
-> both detach boundaries
-> observed gradient ownership
-> selected-support blind spot
-> reusable full-support form for C05
```

And code/evidence demonstrates the intended ownership without breaking frozen upstream semantics.

---

## 10. Codex first-turn contract

When the learner starts C04 locally, the first Codex response must **not** implement the chapter.

First:

1. confirm branch `learn/phase2` and inspect current C03/C01/support/Main surfaces;
2. read this task and `CODE_DESIGN_REHEARSAL_PROTOCOL.md`;
3. show the current module-level producer/consumer map;
4. identify what data C04 needs and where each item currently exists;
5. list 2-3 plausible interface designs and their trade-offs;
6. recommend a first design checkpoint;
7. stop for learner discussion/confirmation.

Do not create files, edit source, expose acceptance assertions, or write the complete KL implementation in that first turn unless the learner explicitly overrides this contract.
