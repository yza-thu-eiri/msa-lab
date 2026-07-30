# msa_lab

`msa_lab` is a learner-first repository that grows from a verified dense causal GQA baseline toward MiniMax Sparse Attention References, training integration, GPU kernels, and production-oriented mechanisms.

The learner writes the first attempt. Tests, debugger inputs, task cards, and Codex guidance then improve it one engineering dimension at a time.

## Branch model

| Branch | Role | Normal rule |
|---|---|---|
| `main` | Stable dense GQA baseline | Keep reproducible; do not develop active learning checkpoints directly here |
| `learn/p1-c01-c02` | Active Phase 1 learning branch | Current C01 work; C02 prepared but blocked by C01 |

The learning branch is based on `main`. Current checkpoint work remains on the learning branch until the learner explicitly requests promotion or merge after the relevant gate is confirmed.

Always verify before work:

```bash
git branch --show-current
```

For the current exercise, the expected result is:

```text
learn/p1-c01-c02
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

Fresh source, terminal output, and debugger observations provide evidence. `CURRENT_STATE.md` is the single branch-local progress pointer.

## Current learning order

```text
P1-C01 fixed block IDs
→ effective causal token support
→ P1-C02 masked-dense semantic Oracle
→ later Phase 1 References
```

## Start a coding session

From the repository root:

```bash
git switch learn/p1-c01-c02
git pull --ff-only origin learn/p1-c01-c02
git branch --show-current
python -m pytest -q
```

Then use the tasks and debug profiles under `.vscode/`.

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

## Validation ladder

```text
diagnostic case
→ chapter acceptance
→ compile and dense baseline
→ optional transfer check
```

A transfer failure does not erase a completed semantic checkpoint. It identifies later PyTorch robustness work and prevents calling the module production-ready.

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

The current Phase 1 target is a trustworthy semantic Reference, not a fused kernel.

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
python -m pip install -e '.[dev]'
python -m compileall -q src
python -m pytest -q
python -m msa_lab.training.cli --config configs/dense_smoke.json
```

GPU smoke runs, profilers, and benchmarks are evidence-producing tasks. Report them only after they run on the stated hardware.
