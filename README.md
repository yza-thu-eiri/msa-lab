# msa_lab

`msa_lab` is a learner-first MiniMax Sparse Attention reproduction and learning repository. It grows from a verified dense causal GQA baseline to transparent sparse-attention References, learned routing/training semantics, and later production-oriented GPU execution.

The learner owns the central reasoning and participates meaningfully in implementation. Coaching adapts to conceptual, tensor-decomposition, PyTorch/API, codebase-integration, and new-tool/domain blockers; learner-first does not mean blank-page-first.

## Branch model

| Branch | Role | Normal rule |
|---|---|---|
| `main` | Stable dense GQA baseline and promoted milestones | Do not develop active learning checkpoints directly here |
| `learn/phase1` | Frozen cumulative Phase 1 line | C01-C04 correctness References + C05 GPU evidence |
| `learn/phase2` | Cumulative Phase 2 learned-routing/training-semantics line | Current course state is declared in `CURRENT_STATE.md` |

Always verify before branch-specific work:

```bash
git branch --show-current
```

For the current prepared Phase 2 course, the expected branch is:

```text
learn/phase2
```

## Current course state

Phase 1 is complete and frozen. Phase 2 V2.1 is prepared; no Phase 2 chapter is active yet.

```text
P2-C01 Index / causal BlockMax                 PREPARED — NOT ACTIVE
-> P2-C02 Selection contract
-> P2-C03 one-layer complete MSA
-> FORWARD HALF CLOSED
-> P2-C04 routing KL / gradient ownership
-> P2-C05 warmup / sparse switch / exact resume
-> P2-C06 tiny routing training / diagnostics
-> GATE-P2

post-Gate optional:
P2-C07 Dense -> MSA transfer / CPT
```

The core Phase 2 goal is a trustworthy learned-routing training system, not a fast sparse kernel.

## Navigation

Use the compact control plane first:

```text
README.md
-> AGENTS.md
-> docs/course_context/CURRENT_STATE.md
-> docs/course_context/CONTEXT_ROUTING.md
-> docs/course_context/LEARNER_CURRICULUM_PROFILE.md
-> docs/learning/COACHING_PROTOCOL.md
-> docs/course_context/PATCH_GATE_P1_TO_P2-C01.md
-> Phase 2 roadmap + only the prepared/active chapter section in docs/learning/PHASE2_CODE_TASKS.md
```

Read `docs/learning/PYTORCH_PHASE2_NOTES.md` only when API/implementation context is useful. Do not preload future chapter implementation detail or acceptance assertions.

## Phase 1 frozen inputs

These remain transparent correctness Oracles and are read-only by default:

```text
src/msa_lab/contracts/support.py
src/msa_lab/reference/masked_dense.py
src/msa_lab/reference/gathered_sparse.py
src/msa_lab/reference/gathered_sparse_backward.py
```

Frozen GPU evidence:

```text
benchmarks/reference/benchmark_forward.py
evidence/p1_c05_gpu_facts.md
```

Do not refactor the frozen References for Phase 2 convenience or benchmark speed.

## Repository lanes

| Path | Purpose |
|---|---|
| `src/msa_lab/` | Real implementation and training infrastructure |
| `tests/` | Stable baseline regression |
| `learning_tasks/` | Chapter acceptance contracts |
| `learning_debug/` | Focused deterministic diagnostics |
| `learning_transfer/` | Optional next-maturity probes |
| `docs/learning/` | Practice boards, API notes, coaching protocol |
| `docs/course_context/` | Course state, routing, phase contracts, learner profile |

## Existing training foundation

The dense seed already includes:

- small causal GQA language model;
- attention backend interface;
- synthetic next-token task;
- train/eval/generate closure;
- metrics and run manifests;
- checkpoint/resume with optimizer/scheduler/RNG/data-generator state;
- CPU regression and A4000 validation paths.

Phase 2 should extend this infrastructure rather than create a parallel training/checkpoint system.

## Start a local Phase 2 session

For a new device or a clean environment, first follow:

```text
docs/course_context/WORKSPACE_BOOTSTRAP.md
```

From an existing checkout:

```bash
git status
git fetch origin
git switch learn/phase2
git pull --ff-only origin learn/phase2
git branch --show-current
.venv/bin/python -m compileall -q src
.venv/bin/python -m pytest -q
```

Then read `docs/course_context/START_CODEX_SESSION.md`.

`P2-C01` must be explicitly activated before learner-owned Phase 2 implementation begins.

## Learning-to-production ladder

```text
semantic correctness
-> public contract
-> readable Reference
-> PyTorch/device/dtype/training robustness
-> evidence and failure diagnosis
-> general production principle
-> MiniMax-specific mapping
-> later GPU execution engineering
```

Phase 2 stays on learned-routing/training semantics. Packed scheduling, Triton/CUDA kernels, reverse metadata, custom autograd backend replacement, online-softmax production tiling, and large-N production benchmarking remain deferred to later phases.
