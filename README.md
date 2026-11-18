# msa_lab

`msa_lab` is a learner-first MiniMax Sparse Attention reproduction and learning repository. It grows from a verified dense causal GQA baseline to transparent sparse-attention References, learned routing/training semantics, and later production-oriented GPU execution.

The learner owns problem analysis, architecture, decomposition and core implementation. The wider goal is research-led Algorithm–Infra Co-design across GPU execution, state management, training, runtime and distributed systems. The canonical sequential P3–P7 curriculum and historical ID mapping are in [AI_INFRA_CURRICULUM](docs/learning/AI_INFRA_CURRICULUM.md); [LONG_TERM_ROADMAP](docs/learning/LONG_TERM_ROADMAP.md) is navigation only. The repository keeps transparent correctness Oracles even when later phases introduce more mature execution paths.

## Branch model

| Branch | Role |
|---|---|
| `main` | Stable dense GQA baseline and promoted milestones |
| `learn/phase1` | Frozen cumulative Phase 1 correctness/performance line |
| `learn/phase2` | Frozen cumulative Phase 2 learned-routing/training-semantics line |
| `learn/phase3` | Current Phase 3 learning line (active chapter/task via CURRENT_STATE) |
| `chore/*` | Temporary maintenance/refactor branches; merge back only after verification |

Always verify before branch-specific work:

```bash
git branch --show-current
```

Live course state is maintained only in:

```text
docs/course_context/CURRENT_STATE.md
```

Do not infer the active chapter from README, historical task cards, transition docs, or old commits.

## Normal Codex navigation

Use the compact control plane:

```text
AGENTS.md
-> docs/course_context/CURRENT_STATE.md
-> docs/learning/COACHING_PROTOCOL.md
-> active task card named by CURRENT_STATE (if not null)
-> only source / handoff / API notes required by that task
```

Cold/on-demand context includes learner profile, completed chapter cards, Foundation reading material, Phase 1 detailed artifacts, PyTorch notes, old transition/startup docs, and acceptance assertions.

## Repository lanes

| Path | Purpose |
|---|---|
| `src/msa_lab/` | Implementation and training infrastructure |
| `tests/` | Stable baseline regression |
| `learning_tasks/` | Chapter acceptance contracts |
| `learning_debug/` | Focused deterministic diagnostics |
| `learning_transfer/` | Optional next-maturity probes |
| `learning_scratch/` | Learner-owned temporary learning implementations |
| `docs/learning/` | Roadmaps, task cards, API/debug notes, coaching protocol |
| `docs/course_context/` | Live state, learner profile, phase summaries, ownership and historical course context |
| `evidence/` | Frozen or explicitly recorded measurement evidence |

## Reference and production lanes

Phase 1 transparent correctness Oracles include:

```text
src/msa_lab/contracts/support.py
src/msa_lab/reference/masked_dense.py
src/msa_lab/reference/gathered_sparse.py
src/msa_lab/reference/gathered_sparse_backward.py
```

Their transparency is intentional. Do not rewrite them merely for aesthetics or benchmark speed.

```text
semantic correctness
-> stable contract
-> readable Reference
-> PyTorch/device/dtype/training robustness
-> learned routing/training semantics
-> evidence and failure diagnosis
-> later mature GPU execution
```

When performance phases arrive, the normal strategy is to keep the transparent Reference as a correctness Oracle, build a separate mature execution path, and prove parity.

## Existing training foundation

The dense seed includes:

- small causal GQA language model;
- attention backend interface;
- synthetic next-token task;
- train/eval/generate closure;
- metrics and run manifests;
- checkpoint/resume with optimizer/scheduler/RNG/data-generator state;
- CPU regression and A4000 validation paths.

Later routing/training work should extend this infrastructure rather than create a parallel training/checkpoint system without a concrete need.

## Restore a workspace

For a fresh machine:

```bash
git clone git@github.com:yza-thu-eiri/msa-lab.git
cd msa-lab
git fetch --prune origin
git switch --track -c learn/phase3 origin/learn/phase3
# Only if the local environment is missing and you explicitly authorize setup:
# uv python install 3.12.13
# uv sync --extra dev --locked
```

For an existing checkout:

```bash
git status --short --branch
git branch --show-current
# Stop if not on learn/phase3 or if the worktree is dirty.
git fetch origin
# When confirmed clean and already on learn/phase3:
git merge --ff-only origin/learn/phase3
```

Do not switch branches, stash, reset, overwrite work or run setup/GPU tests automatically. If the current branch differs or fast-forward is impossible, stop and inspect. Run local setup/tests only after authorization. Do not copy `.venv` between machines. Machine-specific GPU benchmark/profiler numbers remain historical evidence rather than portable expectations.

After environment verification, resume only from:

```text
AGENTS.md
-> docs/course_context/CURRENT_STATE.md
```

The active task and any task-specific source/handoff are then discovered from `CURRENT_STATE.md`.
