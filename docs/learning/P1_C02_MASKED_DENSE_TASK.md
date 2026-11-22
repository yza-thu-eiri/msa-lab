# P1-C02 Code Exercise — Masked-dense Oracle

## Teaching prerequisite

Begin only after P1-C01 has passed on the learner's own branch. The tutor must teach the C02 mechanisms before implementation; repository history, branch names, or a previous learner's notes are not evidence that this learner has studied them.

The required teaching topics are:

- the relationship between query heads, KV heads, and the within-group head count;
- why query heads in one KV group share K/V and support but retain independent attention distributions and outputs;
- the mathematical meaning of scaled query-key scores;
- how effective support constrains probability normalization;
- why masked positions must contribute zero probability and why an empty support row is invalid;
- the meaning of per-query-head output and natural-log LSE;
- how to reason about retained and reduced axes without being given an implementation-specific tensor-operation sequence.

## Prerequisite evidence

Before starting C02, collect fresh local evidence on the learner's current branch by running:

```bash
python -m pytest -q learning_tasks/phase1/test_p1_c01_support.py
python -m pytest -q
```

Do not infer success from repository state alone. If fresh local output contradicts the learner's prior report, stop C02 edits and report the regression.

Modify only:

```text
src/msa_lab/reference/masked_dense.py
```

Treat as read-only:

```text
learning_tasks/phase1/test_p1_c02_masked_dense.py
```

The acceptance file contains an independent tiny Oracle for judging results. Use it as evidence, not as code to copy into the learner-owned implementation.

## Goal

Implement a semantic Oracle with this public interface:

```python
import torch
from msa_lab.backends.base import AttentionOutput

def masked_dense_gqa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_ids: torch.Tensor,
    *,
    block_size: int,
) -> AttentionOutput: ...
```

Expected layouts:

```text
Q       [B,N,Hq,D]
K, V    [B,N,Hkv,D]
O       [B,N,Hq,D]
LSE     [B,N,Hq]
G       = Hq / Hkv
```

The Oracle may compute dense scores. Its purpose is to express exact fixed-selection semantics independently from the gathered sparse implementation and future GPU kernels.

The return type `AttentionOutput` is defined in
`src/msa_lab/backends/base.py`. It carries the model-facing `output`, optional
natural-log `lse`, and an `aux` dictionary; this chapter's required contract is
the `output` and `lse` fields.

## Before coding

After the tutor has completed the C02 theory teaching, answer these questions before coding. Do not treat this list as a substitute for the lesson:

1. Why do query heads within one GQA group share K, V, and support but still produce different scores and outputs?
2. Which axes must remain after the Q·K reduction?
3. Which axis softmax normalizes?
4. Why is LSE per query head rather than per KV group?
5. Why should this Oracle avoid copying the dense backend's exact implementation path?

## Checkpoint C02-A — Input contract and explicit GQA view

Validate:

- rank and compatible batch/sequence/head dimensions;
- matching K/V shapes;
- valid `Hq / Hkv` grouping;
- positive head dimension `D`;
- common device and floating dtype for Q/K/V;
- metadata alignment with `B`, `N`, and `Hkv`;
- positive block size.

Then derive a grouped view of query heads that makes both the KV-group axis and the within-group query-head axis explicit.

Debugger observations:

```text
q.shape
grouped-q shape
Hq, Hkv, and G
head ordering before and after grouping
```

Do not compute scores until you can map one original query-head index to `(kv_group, head_within_group)`.

## Checkpoint C02-B — Full score tensor

Compute all query-key dot products while keeping these semantic axes explicit:

```text
batch, KV group, head within group, query token, key token
```

Requirements:

- reduction occurs only over head dimension `D`;
- a query group never reads another KV group's K;
- scale uses the Q/K head dimension;
- output shape is confirmed in the debugger rather than assumed.

## Checkpoint C02-C — Support-mask alignment

Consume the C01 group mask and align it with the score tensor.

Requirements:

- all heads within a KV group share the same support;
- support is broadcast only over the within-group head axis;
- invalid scores are excluded before softmax/LSE;
- no valid row is fully masked because C01 enforces non-empty support.

Before coding, write the source mask axes and target score axes side by side and determine the required axis movement/insertion.

## Checkpoint C02-D — Probabilities, LSE, and value aggregation

Compute:

- normalized probabilities along the key axis;
- natural-log LSE for every query head;
- weighted value aggregation over keys.

Required reasoning:

- identify which axis disappears in LSE;
- identify which axis disappears in P·V and which `D` survives;
- understand which PyTorch operations provide stable max-shift behavior;
- keep ordinary PyTorch autograd.

## Checkpoint C02-E — Restore model layout

Restore output and LSE to model-facing head order.

Before reshaping, verify that KV-group and within-group head axes are adjacent and ordered consistently with the original `Hq` layout. A reshape does not infer semantics.

## Acceptance coverage

The chapter tests check, among other properties:

- all support equals dense causal GQA;
- block-size-one token selection;
- hand-written independent masks;
- correct O/LSE shapes;
- group sharing with head-specific outputs;
- output and LSE retain their ordinary autograd paths independently;
- batch and KV-group support remain independent under asymmetric selections;
- zero head dimension is rejected;
- unselected K/V invariance;
- selection-order and future-only no-op behavior;
- invalid shapes, grouping, dtype, and metadata alignment.

Run:

```bash
python -m pytest -q learning_tasks/phase1/test_p1_c02_masked_dense.py
```

Then preserve the upstream chapter and repository baseline:

```bash
python -m pytest -q learning_tasks/phase1/test_p1_c01_support.py
python -m compileall -q src
python -m pytest -q
```

## What good looks like at this stage

A good C02 Oracle is:

- independent enough to judge later gathered or Triton paths;
- explicit about grouped-head semantics;
- numerically clear;
- readable by following shapes from Q/K/V to scores, support, probabilities, O, and LSE;
- not optimized for memory or speed.

## Chapter completion report

At the end of C02, report:

```text
Branch:
Current gate:
Changed source:
Checkpoint evidence A-E:
Commands run:
Observed results:
Key grouped shapes:
One hand-checked row:
First real bug and cause:
Next robustness concern:
Deferred production concern:
```

Do not update progress state, commit, push, merge, or begin P1-C03 without explicit learner authorization.

## Deferred production concerns

Do not implement yet:

- sparse gather or variable-length support;
- online softmax and partial combine;
- FP16/BF16 accumulation policy;
- custom autograd/backward;
- backend registry and training integration;
- Triton/CUDA scheduling and benchmarking.


## Error-message convention

For rejected inputs, raise `ValueError` with concise English text that names the
violated semantic category and, where useful, the affected tensor or axis.
Acceptance and debugger checks match category keywords (for example
`duplicate`, `range`, `padding`, `empty`/`support`, `shape`/`4D`,
`dtype`/`type`, `device`, `batch`, `query`/`sequence`, `block`, or `head`/`GQA`). They do not require
one exact sentence. Keep the message diagnostic rather than tailoring it to one
specific regular expression.

## Hints

Request only one level at a time from:

```text
docs/learning/hints/P1_C02_HINTS.md
```
