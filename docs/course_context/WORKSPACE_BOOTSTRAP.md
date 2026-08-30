# Reproduce the MSA Learning Workspace

This document rebuilds the repository, Python environment, Codex skills, and
course context on a new machine. It restores the learning workflow; it does not
activate P2-C01 or reproduce machine-specific benchmark timings.

## Reproducibility contract

Tracked inputs:

```text
.python-version                         exact CPython request
pyproject.toml                          direct dependencies and CUDA wheel source
uv.lock                                 complete resolved dependency graph
.agents/skills/                         repository-scoped Codex skills
AGENTS.md                               durable repository rules
task_plan.md / findings.md / progress.md persistent cross-session working memory
docs/course_context/                    course state, routing, profile, and handoff
```

Validated reference environment on 2026-08-30:

```text
uv              0.11.23
Python          3.12.13
PyTorch         2.11.0+cu128
CUDA runtime    12.8
pytest          9.1.1
NumPy           2.5.1
GPU             NVIDIA RTX A4000, SM86
```

The PyTorch package comes from the official CUDA 12.8 wheel index declared in
`pyproject.toml`. The wheel supplies its CUDA runtime dependencies. The host
still needs a compatible NVIDIA driver and GPU for CUDA checks.

## 1. Clone and restore the course branch

For a fresh clone:

```bash
git clone git@github.com:yza-thu-eiri/msa-lab.git
cd msa-lab
git fetch --prune origin
git switch --track -c learn/phase2 origin/learn/phase2
git branch --show-current
```

The final command must print:

```text
learn/phase2
```

For an existing checkout:

```bash
git fetch --prune origin
git switch learn/phase2
git pull --ff-only origin learn/phase2
```

Do not merge Phase 2 into the frozen `learn/phase1` line.

## 2. Install uv and reconstruct `.venv`

Install `uv` from its official distribution on the new machine, then confirm
the tool is available:

```bash
uv --version
```

This workspace was locked with uv 0.11.23. From the repository root run:

```bash
uv python install 3.12.13
uv sync --extra dev --locked
```

`uv sync` creates `.venv`, installs the editable `msa-lab` package, and uses
only versions recorded in `uv.lock`. Do not copy `.venv` between machines.

Verify the resolved software identity:

```bash
.venv/bin/python -c "import torch, pytest, numpy; print(torch.__version__, torch.version.cuda, pytest.__version__, numpy.__version__)"
```

Expected core versions:

```text
2.11.0+cu128 12.8 9.1.1 2.5.1
```

## 3. Verify CUDA and repository health

Check the current device without rerunning the frozen benchmark or profiler:

```bash
.venv/bin/python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else None); print(torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None)"
.venv/bin/python -m compileall -q src
.venv/bin/python -m pytest -q
```

The semantic/test environment can run on another supported device, but C05
latency and Profiler evidence are specific to the recorded A4000/SM86 machine.
Equal package versions do not make different GPU timings interchangeable.

## 4. Restore the Codex learning experience

Launch Codex from the repository root. Codex discovers checked-in repository
skills from:

```text
.agents/skills/academic-researcher/
.agents/skills/planning-with-files/
```

If newly cloned skills do not appear in the skill selector, restart Codex.
These repo-scoped copies are the portable project workflow; no matching
user-level installation is required.

Before continuing the course, read in order:

```text
AGENTS.md
docs/course_context/CURRENT_STATE.md
docs/course_context/CONTEXT_ROUTING.md
docs/course_context/LEARNER_CURRICULUM_PROFILE.md
docs/learning/COACHING_PROTOCOL.md
docs/course_context/PATCH_GATE_P1_TO_P2-C01.md
docs/learning/PHASE2_CODE_TASKS.md (overview + prepared/active chapter only)
task_plan.md
findings.md
progress.md
```

Then use `docs/course_context/START_CODEX_SESSION.md`. At the current commit,
P2-C01 is prepared but not active; restoring the workspace does not authorize
implementation.

## 5. External and intentionally untracked state

Do not commit or copy:

- `.venv/`;
- credentials, SSH keys, connector authorization, or user Codex config;
- large local Profiler trace JSON files;
- `runs/`, checkpoints, model weights, and runtime evidence excluded by
  `.gitignore`.

The historical GitHub plugin skill was supplied by an external plugin cache and
is not part of the portable repository. Public paper/source research remains
available through the checked-in `academic-researcher` skill plus normal Git or
web tools. Any private GitHub connector must be authorized separately on each
device.

## 6. Fast recovery check

The workspace is ready when all are true:

1. `git status --short --branch` shows `learn/phase2` with no unexpected changes;
2. `CURRENT_STATE.md` also declares `learn/phase2`;
3. `uv sync --extra dev --locked --dry-run` proposes no package changes;
4. the core version command prints the expected versions;
5. compileall and the stable pytest suite pass;
6. both repo skills are visible to Codex;
7. the three planning files explain the last completed action and next step.
