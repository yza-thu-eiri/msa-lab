# P1-C02 Code Exercise — Masked-dense Oracle

## Activation status

P1-C02 is active on:

```text
learn/p1-c01-c02
```

The learner has explicitly reported P1-C01 completed and locally verified. The full C02 assignment is transferred to local Codex work; execute checkpoints A-E incrementally rather than treating only raw score computation as the whole task.

## Webpage theory handoff

The learner has already studied and understood:

- `Q [B,N,Hq,D]`, `K/V [B,N,Hkv,D]`, `O [B,N,Hq,D]`, and `LSE [B,N,Hq]`;
- contiguous GQA mapping `g(h) = floor(h / G)`, `G = Hq / Hkv`;
- why one token has `Hq` query-head vectors and why the earlier scalar example used only `D=1` for hand calculation;
- why heads within one KV group share K, V, and support but retain independent scores, probabilities, O, and LSE;
- how the C01 group mask `[B,N,Hkv,N]` maps/broadcasts to query-head or grouped-score axes;
- why masked logits use `-inf` instead of an arbitrary finite negative constant;
- why softmax and logsumexp reduce the key-token axis;
- why empty effective support is an invalid upstream state that C01 must reject;
- how O and natural-log LSE are formed;
- why an Oracle needs independent golden fixtures, dense-limit checks, invariance checks, no-op checks, and explicit fail cases.

Do not repeat the full theory lesson by default. Ask the learner to state the planned shapes for the active checkpoint, then begin implementation coaching.

## Prerequisite evidence

The learner reports the C01 core gate was locally verified before this activation. At the start of the local session, preserve evidence by running or confirming fresh output for:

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

Implement a semantic Oracle:

```python
masked_dense_gqa(q, k, v, block_ids, block_size=...)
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

## Before coding

The webpage theory has covered the following questions. Codex should ask for a compact learner restatement only when needed for the active checkpoint, not restart a broad lecture:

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
Webpage handoff status:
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

## Hints

Request only one level at a time from:

```text
docs/learning/hints/P1_C02_HINTS.md
```
