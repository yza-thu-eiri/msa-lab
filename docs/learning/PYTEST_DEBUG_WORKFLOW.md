# VS Code Debug Workflow — pytest + Real Implementation

## Core rule

Debug the real learner-owned function through deterministic pytest drivers:

```text
pytest creates a diagnostic input
→ calls the real function under src/msa_lab/
→ debugger stops inside learner code
→ inspect shapes, values, dtype, and device
→ identify the first incorrect semantic transition
```

Do not maintain a second copied implementation in a notebook or scratch file.

## Test lanes

| Lane | Purpose | Expected status during work |
|---|---|---|
| `learning_debug/` | high-information breakpoint drivers | may fail |
| `learning_tasks/` | read-only chapter contract | fails until chapter is complete |
| `tests/` | dense repository baseline | should stay green |
| `learning_transfer/` | next robustness concern | optional and may fail |

## VS Code setup

The repository provides:

```text
.vscode/settings.json
.vscode/tasks.json
.vscode/launch.json
```

The selected interpreter is expected at:

```text
${workspaceFolder}/.venv/bin/python
```

The Test Explorer discovers only the stable `tests/` lane by default. Learning
and transfer suites are run through named tasks so an expected exercise failure
is not confused with a broken dense baseline.

## P1-C01 debugger path

Open:

```text
src/msa_lab/contracts/support.py
```

Useful observations, adapted to your variable names:

```python
block_ids.shape
block_ids.dtype
block_ids.device
block_ids[0, 5, 0]
tuple(token_ids.shape)
token_ids.device
tuple(query_positions.shape)
torch.where(group_mask[0, 5, 0])[0]
group_mask.any(dim=-1)
```

Ask semantic questions while stepping:

- Which input row produced this candidate token?
- Is this dimension batch, query, group, slot, offset, or key?
- Can padding write a true value after clamping?
- Which axis is reduced when checking an empty row?
- Was every temporary created on the input device?

## P1-C02 debugger path

Open only after C01 passes:

```text
src/msa_lab/reference/masked_dense.py
```

Useful observations:

```python
q.shape
k.shape
v.shape
group_size
tuple(q_grouped.shape)
tuple(scores.shape)
tuple(group_mask.shape)
tuple(probs.shape)
tuple(output_grouped.shape)
tuple(lse_grouped.shape)
```

Before every `permute`, `unsqueeze`, or `reshape`, write the semantic axis order
on paper or in a temporary comment. After the operation, verify it in Variables
or Watch.

## P1-C03 debugger path

Completed forward source:

```text
src/msa_lab/reference/gathered_sparse.py
```

Useful row-level observations:

```text
support row       [N]
selected indices  [M]
Q group           [G,D]
selected K/V      [M,D]
scores/P          [G,M]
output            [G,D]
LSE               [G]
```

## P1-C04 debugger path

Active learner-owned source:

```text
src/msa_lab/reference/gathered_sparse_backward.py
```

Prepared launch profiles:

```text
P1-C04 active: one gradient row
P1-C04 boundary: one-token support
P1-C04 gate: formal acceptance
```

Start with the one-row driver and place breakpoints only inside the active
checkpoint. For each backward intermediate, record:

```text
current target gradient
its required output shape
which forward outputs it influences
the axis whose paths are summed
whether the result is local-selected or original-token storage
```

Useful observations once the learner creates these variables:

```text
selected indices      [M]
Q group               [G,D]
selected K/V          [M,D]
probability            [G,M]
grad output group      [G,D]
grad probability       [G,M]
grad score             [G,M]
grad selected K/V      [M,D]
grad Q group           [G,D]
original dK/dV         [B,N,Hkv,D]
```

Do not inspect every C04 acceptance assertion before the first attempt. Use the
diagnostic failure and one relevant assertion to localize the current
checkpoint.

## Named task progression

For completed upstream work:

```text
P1-C01: acceptance
→ P1-C02: acceptance
→ P1-C03: acceptance
```

For active C04:

```text
P1-C04: gradient-row diagnostic
→ P1-C04: one-token diagnostic when C04-C is reached
→ P1-C04: acceptance
→ P1-C04: core gate
→ optional P1-C04: low-precision transfer
```

The scaffold intentionally raises `NotImplementedError`; initial C04 diagnostic
failure is expected and is not a baseline regression.

## How to use Codex during debugging

Send only the smallest useful evidence:

```text
Current checkpoint:
My intended semantics:
First failing test:
Full traceback:
Observed shapes/values at the breakpoint:
My explanation:
Requested hint level H0-H5:
```

Codex should identify one blocking issue, not rewrite the whole function. Ask
for a higher hint level only after trying the current one.

## Completion evidence

A chapter report must distinguish:

- commands actually run;
- observed pass/fail output;
- the semantic invariant now understood;
- the next transfer concern;
- the production concern deliberately deferred.
