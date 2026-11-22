# P1-C03 Start Card — Gathered Sparse Reference

**Purpose:** teach why a gathered Reference can express the same selected-attention semantics as the masked-dense Oracle while accessing only effective selected K/V rows.

Read the [Task Card](../../../../learning/P1_C03_GATHERED_REFERENCE_TASK.md), [Coaching Protocol](../../../../learning/COACHING_PROTOCOL.md), and [Current State](../../../CURRENT_STATE.md). C03 starts only after C02's core Gate has been verified on the learner's branch.

## Starting point

C01 defines effective causal support. C02 defines the masked-dense semantic Oracle. Do not assume that the learner has independently understood the difference between dense masking and actually gathering selected data; teach that distinction explicitly.

## Teaching Progression

### A — Masking and gathering have different data-access meanings

Teach the difference between:
- computing over the full key-token domain and excluding unsupported positions from the mathematical result;
- selecting the effective support positions and computing only over those selected K/V rows.

Both can represent the same attention semantics. They do not represent the same amount or pattern of work.

Use a small support example such as key positions [0,2,5] from a sequence of length 6. Explain that the selected row contains M=3 key positions, while the original key-token domain has length 6.

### B — The row is the semantic unit

Teach why one fixed (batch, query, KV group) row has a query-head group, a selected K/V set, one independent attention distribution per query head, and one output/LSE value per query head.

Explain that M is determined by the effective support of this row and can differ across rows. Do not prematurely treat M as a single global fixed length.

### C — Canonical indices and permutation invariance

Teach the difference between raw block metadata order and the mathematical set of selected token positions. Explain why a consistent permutation of selected K and V rows leaves the attention result unchanged, while a canonical token order makes the Reference easier to inspect and compare.

Raw metadata validation remains C01's responsibility. C03 must consume the effective support without silently repairing malformed metadata.

### D — Reference semantics versus production execution

Teach why a transparent Python-loop Reference is useful as a semantic Oracle even though it is not a production GPU execution strategy. Its job is to make the selected-only behavior and O/LSE result auditable.

Mention production concerns only at the level needed to understand this boundary. Do not teach future kernel tiling, online-softmax implementation, or scheduling as part of C03.

## Teaching / implementation boundary

Teach A–D in coherent turns, one mechanism per reply. After the learner can explain dense masking versus selected access, row-local M, canonical support, and the Reference's purpose, let them implement C03-A through C03-E.

Do not provide the complete gather/score/softmax/output code path or a variable-by-variable recipe. Give a minimal isolated PyTorch API example only when an actual API blocker appears.

## First action

Start with Teaching Progression A. Use the same mathematical support set to compare the two data-access meanings; do not begin by asking the learner to write a loop.
