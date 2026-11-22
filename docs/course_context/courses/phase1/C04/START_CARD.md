# P1-C04 Start Card — Numerics and Manual Gradients

**Purpose:** teach the derivative and numerical-validation mechanisms required to implement a transparent manual backward for fixed-selection gathered sparse GQA.

Read the [Task Card](../../../../learning/P1_C04_NUMERICS_GRADIENTS_TASK.md), [Coaching Protocol](../../../../learning/COACHING_PROTOCOL.md), and [Current State](../../../CURRENT_STATE.md). C04 starts only after C01–C03 core Gates have been verified on the learner's branch.

## Starting point

The forward semantic contract is already defined by C01–C03. Do not assume the learner has mastered the backward derivation or PyTorch's gradient ownership implications. Teach each new derivative mechanism before asking for its implementation.

The selection metadata is fixed and discrete in this chapter. The target is the gradients of Q, K, and V—not gradients of block IDs or selection decisions.

## Teaching Progression

### A — What the backward function receives and returns

Teach the meaning of upstream gradients from output and the optional LSE output. Explain that a backward function computes how a scalar objective changes with respect to each original model-facing input.

Distinguish a saved forward quantity used to reconstruct the backward from an output that itself receives an upstream gradient. Explain why these are different contracts.

### B — Output aggregation and shared V ownership

Start from the mathematical role of the probability-weighted V aggregation. Derive how an upstream output gradient influences probabilities and selected V values.

Then explain GQA ownership: multiple query heads share a KV group, so their contributions to the same selected V rows must accumulate. Use a small independent matrix example to teach retained versus contracted axes, but do not give the target C04 formula set.

### C — Softmax vector-Jacobian product and optional LSE gradient

Teach why a score position influences every probability in its own normalization row. Derive the vector-Jacobian product for a row without constructing a full square Jacobian.

Then introduce the optional LSE upstream contribution and explain how it changes the score-gradient contract. Use the one-token-support boundary to reason about which gradients can or cannot be nonzero.

### D — Scaled score backward

Teach the derivative of the scaled query-key score with respect to Q and K. Make the contraction axes and the forward scale explicit. Explain why K contributions accumulate across query heads that share the same KV group.

Do not hand over all target formulas at once; derive the current mechanism in response to the learner's questions and progress.

### E — Gather backward and original-token ownership

Teach the difference between a gradient with respect to a gathered view and a gradient with respect to the original K/V storage. Multiple query rows may refer to the same original token, so contributions must accumulate rather than overwrite.

Use a small repeated-index example to explain scatter-add semantics independently of the target implementation.

### F — Numerical validation has layers

Explain why different numerical checks answer different questions:
- float64 manual backward versus autograd tests the derivative implementation;
- float32 comparison against the masked-dense Oracle tests semantic consistency across the two forward formulations;
- low-precision CUDA transfer is an optional robustness check, not a substitute for the core checks.

Explain tolerances as a property of the tested dtype, operation sequence, and comparison—not as a universal pass threshold.

For the optional CUDA transfer, give the learner a first numerical intuition:
FP16 has a narrower exponent range than BF16, while BF16 has fewer mantissa bits.
A max-shifted softmax controls exponential growth, but it cannot repair a score
that already overflowed during the QK computation. Accumulation dtype and the
stability of the LSE path therefore matter. Keep this as a boundary explanation,
not a low-precision implementation recipe or a new core Gate.

## Teaching / implementation boundary

Teach one derivative mechanism per reply. Use an independent small matrix or scalar example before mapping the mechanism to the actual C04 tensors. The learner should be able to identify the target gradient, retained axes, contracted axes, and accumulation owner before implementing each checkpoint.

Do not publish the complete six-formula gradient solution, a target variable naming scheme, or a complete backward implementation. Give local PyTorch API support when a concrete blocker appears.

## First action

Start with Teaching Progression A: distinguish an upstream gradient from saved forward state and explain the fixed-selection boundary. Do not begin by asking the learner to derive an unfamiliar gradient formula.
