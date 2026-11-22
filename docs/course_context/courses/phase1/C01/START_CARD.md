# P1-C01 Start Card — Support Contract

**Purpose:** teach the mathematical meaning of fixed block selection and effective causal token support before the learner implements the support contract.

## MSA context bridge

Ordinary causal self-attention allows every earlier key token to participate, producing a large query-key interaction domain as sequence length grows. MSA introduces block selection to narrow the candidate key region. Selection does not replace attention or causality: the effective support is the intersection of selected blocks and the causal prefix. P1-C01 formalizes that boundary with supplied `block_ids`; it does not yet implement a learned selector, top-k policy, or GPU kernel.

Read the [Task Card](../../../../learning/P1_C01_SUPPORT_TASK.md), [Coaching Protocol](../../../../learning/COACHING_PROTOCOL.md), and [Current State](../../../CURRENT_STATE.md). This card defines how to teach; the Task Card defines what must be implemented and verified.

## Starting point

Do not assume that the learner has seen this repository or completed an earlier MSA course. Establish only the minimum context needed to reason about causal self-attention and a fixed block-selection tensor.

The public input metadata is `block_ids [B,N,Hkv,Ksel]`. The intended output is a boolean support tensor `group_mask [B,N,Hkv,N]`. The four axes of the input and output must be understood semantically, not merely memorized.

## Teaching Progression

### A — Raw metadata is a contract, not a repair request

Teach the difference between:
- a syntactically valid metadata row;
- a malformed row that must be rejected;
- a valid selected-block row whose causal intersection may still be empty.

Explain the role of integer block IDs, the reserved `-1` tail padding value, range constraints, uniqueness, and why padding cannot be followed by another valid ID. Explain why silently sorting, deduplicating, inserting a local block, or clipping invalid IDs would change the caller's selection rather than validate it.

Use a tiny hand-written row. Do not begin with PyTorch operations.

### B — A selected block denotes a token interval

Teach the mathematical mapping from a block ID to the token positions it represents. Explain why the final block may be partial when N is not divisible by the block size, and why the valid token domain ends at N rather than at the nominal end of the last block.

Worked example: with N=10 and block size 4, block 1 represents tokens 4–7 and block 2 represents tokens 8–9. Ask the learner to state the union before applying causality.

### C — Selection and causality are separate constraints

Teach causal visibility as a relation between query position q and key position k. The effective support is the intersection of the selected-token set and the causal visibility set; selecting a block does not make its future tokens visible.

Continue the worked example at q=5: the selected blocks [1,2] contain tokens 4,5,6,7,8,9, but only tokens 4 and 5 are causally visible.

Discuss the counterfactual: if a selected block contains no key position visible to the current query, the effective support is empty even though the raw metadata row itself is valid.

### D — The output is a set over the original key-token axis

Explain why the output has one boolean value per original key-token position, independent of the order in which block IDs were supplied. Distinguish raw metadata slots from the mathematical support set.

Explain the non-empty effective-support invariant and why downstream probability normalization cannot be asked to recover from a row with no valid key.

## Teaching / implementation boundary

The tutor must teach A–D in coherent turns, one core mechanism per reply. Use the Task Card's hand calculation as an anchor, then let the learner perform a fresh small variation before implementation.

After the learner can explain raw validity, interval expansion, causal intersection, and the output contract, move to C01 checkpoints A–C. Do not provide the target implementation or an operator-by-operator recipe.

## First action

Start with Teaching Progression A: use one metadata row to explain why validation and automatic repair are different operations. Do not begin by asking the learner to write code or guess PyTorch APIs.

## Evidence and completion

Use only the C01 Task Card and its acceptance/debug files. A completed implementation must satisfy the Task Card's invariants and gate on the learner's own branch. Do not infer completion from this Starter branch.
