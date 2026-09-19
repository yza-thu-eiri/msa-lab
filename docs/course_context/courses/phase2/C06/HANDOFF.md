# P2-C06 Cold-Start Handoff

Use this file when resuming C06 after a context break. It is intentionally compact enough to reread
before execution, while preserving the design decisions that should not be reopened casually.

## Where we are

```text
P2-C01 complete: Index token score -> causal BlockMax
P2-C02 complete: canonical top-k block selection + forced local
P2-C03 complete: one-layer sparse Main forward
P2-C04 complete: routing KL + gradient ownership
P2-C05 complete: FULL warmup -> SPARSE switch + exact resume

P2-C06 active:
pre-implementation design frozen
next executable step = C06-A Coverage / Oracle helper
```

No C06 Python implementation or runtime evidence exists yet.

## C06 core question

Do not reduce C06 to “loss can be computed”.

The chapter must prove:

> the Router actually learns to preserve the parts of Full Main attention that matter, and the
> resulting sparse path remains usable after the FULL -> SPARSE switch.

## Frozen metric design

For each Main Q head:

```text
Main logits
-> causal softmax
-> per-head probability
```

For GQA:

```text
[B,N,Hq,N]
-> reshape Hq = Hkv * G
-> mean probabilities over G
-> [B,N,Hkv,N]
```

The mean must happen in probability space after per-head softmax, matching C04. One Hkv Router serves
all G Q heads, so the Oracle must also choose one shared block set per Hkv group.

Then:

```text
token probability
-> sum inside each block
-> block attention mass [B,N,Hkv,Nb]
```

Primary metrics:

```text
Router Coverage
= sum of Full Main block mass on actual Router-selected blocks

Oracle Coverage
= maximum Full Main block mass under the SAME:
    - total selected-block budget k
    - current-local block forced into the budget

Router Efficiency
= Router Coverage / Oracle Coverage
```

Interpretation:

- high Oracle, low Router -> Router has room to improve;
- high Oracle, high Router -> task/budget and Router both look healthy;
- low Oracle, Router near Oracle -> inspect k / block_size / task before blaming Router.

Correctness invariant:

```text
Router Coverage <= Oracle Coverage
```

If violated, suspect the metric implementation.

### Which rows enter the final mean?

Only rows where real sparse competition exists:

```text
visible_block_count > k
```

Early causal rows with visible blocks <= k are excluded, because the budget already covers all visible
blocks and they would artificially inflate Coverage toward 1.

Future token probabilities are already zero from causal softmax. Coverage is a scalar diagnostic and
does not need to duplicate C02's -inf / -1 / valid_count metadata pipeline.

## Diagnostic placement

Preferred direction:

```text
src/msa_lab/reference/<routing diagnostics helper>.py
```

The helper owns transparent attention math, not logging/training state.

Do not put attention-specific math into generic `training/metrics.py`.

Main q/k currently live inside `CausalMSAAttention.forward`. Do not promote large q/k tensors through
the trainer API merely for diagnostics. A later minimal integration may let MSA attention call the
transparent helper under a diagnostic request and expose only scalar aux metrics.

During normal SPARSE training, do NOT recompute Full Main every step. Use a low-frequency tiny
diagnostic batch / no_grad Full Oracle path.

## Frozen synthetic task direction

Use a controlled associative-recall-style probe, not a block-native language.

The model still receives an ordinary 1-D token sequence.

First-version pattern:

```text
... Kx Vy ................. Q Kx -> predict Vy
```

Per sample:

- key x is random;
- value y is random;
- K/V position is random;
- query is placed near the end;
- key/query must be separated by blocks; first default constraint:
  `query_block - key_block >= 2`;
- `relevant_block = key_pos // block_size` is diagnostic metadata only;
- the relevant block is NOT part of the model input.

These randomizations prevent shortcuts:

- no fixed key -> value mapping;
- no fixed answer token;
- no fixed answer position.

First version may supervise only the final retrieval target. Do not add local-LM signal until there is a
real need. A local pattern can be added later if we want the task to look more like ordinary LM
training, but it is not required to prove routing learning.

The existing `make_increment_batch` remains a trainer sanity task only. Its next-token rule is solvable
from the current/local token and therefore cannot establish non-local routing learning.

## Frozen tiny-model architecture

Use the existing default two-layer TinyCausalLM shape as the minimal consumer:

```text
token + position embedding
-> Dense Transformer Layer 0
-> MSA Transformer Layer 1
-> final norm
-> LM head
```

Reason:

For the pattern:

```text
Kx Vy ... Q Kx -> Vy
```

the historical value token Vy initially does not know it belongs to Kx. A causal Dense Layer 0 allows
Vy to attend backward to Kx and become contextualized. MSA Layer 1 can then perform the non-local
retrieval.

Therefore:

```text
"one-layer MSA" != "one-layer Transformer model"
```

Do not start by converting every layer to MSA.

## Training progression

### C06-A — metric implementation

Implement a transparent, hand-checkable Coverage / Oracle helper and focused tiny tests.

### C06-B — task implementation

Implement the minimal associative-recall generator and prove FULL-mode task learnability / task sanity.

Useful observations before Router training:

- FULL retrieval accuracy can rise;
- Main attention develops non-trivial block structure;
- Oracle Coverage is meaningfully below/above 1 depending on k/block_size;
- untrained/random Router does not start trivially at Oracle.

### C06-C — real Router training

Integrate Dense Layer0 + MSA Layer1 and optimize:

```text
retrieval_loss + lambda_kl * routing_kl
```

Observe at least:

- retrieval accuracy/loss;
- routing KL;
- Index parameter delta;
- Router Coverage;
- Oracle Coverage.

### C06-D — FULL -> SPARSE

Reuse frozen C05 authority:

```text
global_step < warmup_steps -> full
else                       -> sparse
```

Then inspect the transition without changing module/Main parameter identity.

### C06-E — only problem-driven diagnostics

Only add when needed:

- Block Recall / normalized Score Recall;
- entropy;
- support size/local inclusion;
- extra grad ownership probes;
- one controlled fault;
- one controlled comparison (e.g. no-warmup or changed k/block_size).

### C06-F — multi-layer only after one-layer closure

Do not promote all layers until one-layer training evidence is closed.

## Data roadmap — do not reopen in C06

Long-term durable roadmap is on main:

```text
main: docs/learning/LONG_TERM_ROADMAP.md
```

Current allocation:

```text
C06:
  controlled synthetic diagnostic
  optional tiny real-text smoke only

optional C07:
  WikiText-103 / similar
  mature tokenizer
  token stream + sequence packing
  Dense -> MSA CPT

Phase 3 / 4:
  freeze data while changing kernels/execution

after Gate 4:
  A4000 real-training project
  FineWeb-Edu / FineWeb-Edu-Dedup controlled subsets

later long-context:
  PG19 / Project Gutenberg
```

Do not introduce tokenizer training, FineWeb-scale data engineering, or long-document pipelines into C06.

## First files to reread before executing

```text
AGENTS.md
docs/course_context/CURRENT_STATE.md
docs/learning/COACHING_PROTOCOL.md
docs/learning/P2_C06_TINY_ROUTING_TRAINING_TASK.md
docs/course_context/courses/phase2/C06/task_plan.md
this HANDOFF.md

src/msa_lab/model/msa_attention.py
src/msa_lab/model/tiny_lm.py
src/msa_lab/reference/routing_kl.py
src/msa_lab/reference/selection.py
```

## Exact next action

Do not redesign the chapter.

Start C06-A:

1. design the smallest transparent routing-coverage helper interface;
2. construct one hand-computable tiny Q/K + block_ids fixture;
3. verify:
   - causal probability;
   - GQA probability mean;
   - block mass;
   - sparse-active-row masking;
   - Router Coverage;
   - Oracle Coverage;
   - Router <= Oracle;
4. only after this passes, begin the synthetic generator.

The learner should still write the core learning code. Codex may scaffold tests/interfaces and run narrow
verification, but should not jump ahead and implement the whole chapter.
