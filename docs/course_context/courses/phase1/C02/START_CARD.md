# P1-C02 Start Card — Masked-dense GQA Oracle

**Purpose:** teach the exact fixed-selection causal GQA attention semantics that the masked-dense Reference must express.

Read the [Task Card](../../../../learning/P1_C02_MASKED_DENSE_TASK.md), [Coaching Protocol](../../../../learning/COACHING_PROTOCOL.md), and [Current State](../../../CURRENT_STATE.md). C02 starts only after C01's core Gate has been verified on the learner's branch.

## Starting point

The learner must have a valid C01 support contract. Do not assume that the learner has already studied GQA or the masked-attention derivation. Teach what is needed before implementation.

## Teaching Progression

### A — GQA is shared storage with independent query-head computation

Teach the relationship `Hq = Hkv × G`. For a KV group, its query heads share the same K head, V head, and selected support. They do not share their query vectors, score rows, probability distributions, outputs, or LSE values.

Use a small mapping example with Hq=4 and Hkv=2: query heads 0 and 1 use KV group 0; query heads 2 and 3 use KV group 1. Then explain why two query heads in one group can still produce different attention results.

Do not give the target tensor-operation sequence for constructing the grouped view.

### B — Scores, scale, and support

Teach the mathematical meaning of a query-key dot product and the scale associated with head dimension D. Connect the C01 support set to which key positions are allowed to contribute.

Explain the counterfactual: if an unsupported key receives an ordinary finite score and participates in normalization, it can steal probability mass. Explain why a valid row must contain at least one supported key.

### C — Normalization and LSE

Teach softmax as normalization over the key positions for each independent query head. Teach natural-log LSE as the corresponding log-normalization quantity, also retained per query head.

Explain why the normalization axis is the key-token axis, not the query axis, head axis, or feature dimension. Use a small numerical row to contrast a masked key with a supported key.

### D — Value aggregation and model-facing outputs

Teach the weighted aggregation of V using the normalized probabilities. Explain which dimensions remain in the output and why the final result must return to the original query-head order.

Connect O and LSE to the model-facing `AttentionOutput` type in
`src/msa_lab/backends/base.py`: the container carries `output`, optional
`lse`, and auxiliary tensors. Explain which fields C02 must populate and why
the dense Oracle is intentionally allowed to compute a full score domain while
representing exact selected-support semantics.

## Teaching / implementation boundary

Teach one mechanism per reply. Use a small hand-computable example before discussing tensor operations. The learner should be able to explain GQA sharing, per-head independence, masking, normalization, LSE, and value aggregation before starting C02-A through C02-E.

Do not supply a complete permute/broadcast/matmul sequence, target variable names, or a replacement implementation. When the learner reaches a local PyTorch API blocker, provide a minimal independent example.

## First action

Start with Teaching Progression A. Use the Hq=4, Hkv=2 mapping to explain what is shared and what remains independent. Ask one short prediction only after the distinction is clear.
