# msa_lab

`msa_lab` is a learning-first repository that grows from a verified dense causal GQA baseline toward MiniMax Sparse Attention References, training integration, GPU kernels, and production-oriented mechanisms.

The learner writes the first attempt. Tests, debugger inputs, task cards, and Codex guidance then move that attempt through progressively stronger engineering gates.

## Current branch

```text
learn/p1-c01-c02
```

Current learning order:

```text
P1-C01 fixed block IDs
→ effective causal token support
→ P1-C02 masked-dense semantic Oracle
→ later Phase 1 References
```

The authoritative routing pointer is:

```text
docs/course_context/CURRENT_STATE.md
```

Fresh source code and test output always override a stale status note.

## Start a coding session

From the repository root:

```bash
git switch learn/p1-c01-c02
git pull --ff-only
python -m pytest -q
```

Then read, in order:

```text
AGENTS.md
docs/course_context/CURRENT_STATE.md
docs/learning/COACHING_PROTOCOL.md
docs/learning/PHASE1_CODE_TASKS.md
the active task card
```

In VS Code, use the tasks and debug profiles under `.vscode/` rather than constructing long pytest commands repeatedly.

## Repository lanes

| Path | Purpose | Normal rule |
|---|---|---|
| `src/msa_lab/` | Real implementation | learner-owned source |
| `tests/` | Dense seed regression suite | must remain green |
| `learning_tasks/` | Chapter acceptance contracts | read-only during exercises |
| `learning_debug/` | Deterministic debugger drivers | may fail while learning |
| `learning_transfer/` | Optional next-maturity checks | run after core acceptance |
| `docs/learning/` | Task cards, hints, review protocol | read only as routed |
| `docs/course_context/` | Current state and context routing | compact pointer, not proof |

## Four validation levels

```text
1. diagnostic case      exposes the current bug
2. chapter acceptance   proves the current semantic contract
3. repository baseline  proves dense infrastructure still works
4. transfer check       exposes the next robustness concern
```

A transfer failure does not erase a completed semantic checkpoint. It identifies the next engineering improvement.

## Learning-to-production ladder

Each exercise is reviewed in this order:

```text
semantics
→ contract and failure behavior
→ readable Reference structure
→ PyTorch/device/dtype/numerics
→ performance and allocations
→ production mapping
```

The current Phase 1 target is a clear and trustworthy semantic Reference, not a fused kernel. Production concerns are introduced only when they clarify the next step.

See:

```text
docs/learning/COACHING_PROTOCOL.md
```

## Dense foundation already available

- small dense causal GQA language model;
- attention backend interface;
- synthetic next-token task;
- train/eval/generate closure;
- metrics and run manifests;
- checkpoint/resume and RNG restoration;
- CPU regression tests and an A4000 validation path.

## Quick baseline commands

```bash
python -m pip install -e '.[dev]'
python -m compileall -q src
python -m pytest -q
python -m msa_lab.training.cli --config configs/dense_smoke.json
```

GPU smoke runs, profilers, and benchmarks are evidence-producing tasks and should only be reported after they are actually run on the stated hardware.
