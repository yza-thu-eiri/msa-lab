# msa_lab

`msa_lab` is a learner-first repository that grows from a verified dense causal
GQA baseline toward MiniMax Sparse Attention References, training integration,
GPU kernels, and production-oriented mechanisms.

The learner writes the first attempt. Tests, debugger inputs, task cards, and
Codex guidance then improve it one engineering dimension at a time.

## Branch model

| Branch | Role | Normal rule |
|---|---|---|
| `main` | Stable dense GQA baseline | Keep reproducible; do not develop active learning checkpoints directly here |
| `learn/phase1` | Single cumulative Phase 1 learning line | Current active chapter is declared in `CURRENT_STATE.md` |

Legacy chapter-named branches are historical only. Current Phase 1 work remains
on `learn/phase1` until the learner explicitly requests promotion after a gate is
confirmed.

Always verify before work:

```bash
git branch --show-current
```

For the current exercise, the expected result is:

```text
learn/phase1
```

## Single navigation path

```text
README.md
→ docs/course_context/CURRENT_STATE.md
→ docs/course_context/CONTEXT_ROUTING.md
→ docs/learning/COACHING_PROTOCOL.md
→ docs/learning/PHASE1_CODE_TASKS.md
→ active task card
```

Fresh source, terminal output, and debugger observations provide evidence.
`CURRENT_STATE.md` is the single branch-local progress pointer.

## Current learning order

```text
P1-C01 fixed block IDs and effective support       COMPLETE
→ P1-C02 masked-dense semantic Oracle              COMPLETE
→ P1-C03 gathered sparse forward Reference         COMPLETE
→ P1-C04 numerics and manual gradients             ACTIVE
```

P1-C04 learner-owned source:

```text
src/msa_lab/reference/gathered_sparse_backward.py
```

It is intentionally only a scaffold. The learner implements the gradient logic
checkpoint by checkpoint.

## Start a coding session

From the repository root:

```bash
git status
git fetch origin
git switch learn/phase1
git pull --ff-only origin learn/phase1
git branch --show-current
.venv/bin/python -m pytest -q
```

Read `docs/course_context/START_CODEX_SESSION.md`, then use the tasks and debug
profiles under `.vscode/`.

## Repository lanes

| Path | Purpose | Normal rule |
|---|---|---|
| `src/msa_lab/` | Real implementation | learner-owned source |
| `tests/` | Dense baseline | must remain green |
| `learning_tasks/` | Chapter acceptance contracts | read-only; inspect progressively |
| `learning_debug/` | Deterministic debugger drivers | may fail while learning |
| `learning_transfer/` | Next-maturity checks | optional after the core gate |
| `docs/learning/` | Task cards, hints, coaching protocol | read only as routed |
| `docs/course_context/` | Branch-local state and routing | compact control plane |

## P1-C04 validation ladder

```text
one-row diagnostic
→ float64 manual gradients versus gathered autograd
→ float32 gradients versus masked-dense semantic Oracle
→ boundary and support properties
→ C01-C03 regression and dense baseline
→ optional CUDA FP16/BF16 transfer
```

A transfer failure does not erase a completed semantic checkpoint. It identifies
the next robustness concern and prevents calling the module production-ready.

## Learning-to-production ladder

```text
semantic correctness
→ public contract
→ readable Reference
→ PyTorch/device/dtype/numerics
→ cost and allocation awareness
→ general production principle
→ MiniMax-specific mapping
```

The current Phase 1 target is a trustworthy semantic and gradient Reference, not
a fused kernel.

## Dense foundation

- small dense causal GQA language model;
- attention backend interface;
- synthetic next-token task;
- train/eval/generate closure;
- metrics and run manifests;
- checkpoint/resume and RNG restoration;
- CPU regression tests and an A4000 validation path.

## Baseline commands

```bash
.venv/bin/python -m compileall -q src
.venv/bin/python -m pytest -q
.venv/bin/python -m msa_lab.training.cli --config configs/dense_smoke.json
```

GPU smoke runs, profilers, and benchmarks are evidence-producing tasks. Report
them only after they run on the stated hardware.
