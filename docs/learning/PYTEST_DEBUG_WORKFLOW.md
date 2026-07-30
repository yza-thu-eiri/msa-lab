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

The Test Explorer discovers only the stable `tests/` lane by default. Learning and transfer suites are run through named tasks so an expected exercise failure is not confused with a broken dense baseline.

## P1-C01 debugger path

Open:

```text
src/msa_lab/contracts/support.py
```

Recommended launch profiles:

```text
P1-C01 debug: mixed support matrix
P1-C01 debug: block order invariance
P1-C01 debug: all-future empty row
P1-C01 debug: formal acceptance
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

Prepared launch profiles:

```text
P1-C02 debug: grouped score layout
P1-C02 debug: asymmetric group support
P1-C02 debug: invalid GQA ratio
```

Useful observations:

```python
q.shape
k.shape
v.shape
h_q
h_kv
group_size
tuple(q_grouped.shape)
tuple(scores.shape)
tuple(group_mask.shape)
tuple(head_mask.shape)
tuple(probs.shape)
tuple(output_grouped.shape)
tuple(lse_grouped.shape)
```

Before every `permute`, `unsqueeze`, or `reshape`, write the semantic axis order on paper or in a temporary comment. After the operation, verify it in Variables or Watch.

## Named task progression

For C01:

```text
P1-C01: validator contract
→ P1-C01: public boundary validation
→ P1-C01: mixed support diagnostic
→ P1-C01: acceptance
→ P1-C01: core gate
→ optional P1-C01: transfer checks
```

For C02:

```text
P1-C02: validation subset
→ P1-C02: diagnostic suite
→ P1-C02: acceptance
→ P1-C02: core gate
```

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

Codex should identify one blocking issue, not rewrite the whole function. Ask for a higher hint level only after trying the current one.

## Completion evidence

A chapter report must distinguish:

- commands actually run;
- observed pass/fail output;
- the semantic invariant now understood;
- the next transfer concern;
- the production concern deliberately deferred.
