# Start Here — MSA-Lab Phase 1

## 1. Clone the distribution branch

```bash
git clone --branch starter/phase1 --single-branch https://github.com/yza-thu-eiri/msa-lab.git
cd msa-lab
```

Do not implement directly on `starter/phase1`. Create a learner-owned branch:

```bash
git switch -c learn/<handle>/phase1
```

Replace `<handle>` with a short local identifier. Keep the distribution branch unchanged.

## 2. Read the repository contracts

Read in this order:

1. `AGENTS.md` — permissions, branch and source-ownership rules;
2. `docs/course_context/CURRENT_STATE.md` — the only dynamic course state;
3. `docs/learning/COACHING_PROTOCOL.md` — teaching and practice rules;
4. `docs/learning/P1_START_HERE.md` — Phase 1 scope and test lanes;
5. `docs/course_context/courses/phase1/C01/START_CARD.md` — the first teaching entry;
6. `docs/learning/P1_C01_SUPPORT_TASK.md` — C01 implementation contract.

For a project-aware AI tutor, use `docs/course_context/PROJECT_INSTRUCTIONS.md` as project-level instructions. It is a bootstrap pointer, not a second course authority; the tutor must still read the repository contracts above.

After creating your branch, update only the `learning_branch` field in `CURRENT_STATE.md` to record the branch you actually created. Do not mark a checkpoint complete before its evidence exists.

## Optional: configure an AI tutor

The repository includes [Project Instructions](docs/course_context/PROJECT_INSTRUCTIONS.md) as a short tutor bootstrap file.

- **ChatGPT Project:** add the file to the Project's instructions or project knowledge, and keep the repository connected so the tutor can read the latest branch.
- **Gemini or another AI tutor:** provide the file as the tutor's project instructions and connect the private GitHub repository. Confirm that the tutor can read the current branch before asking it to teach or review.
- **Local coding agent:** point its project-level instructions to this file while preserving `AGENTS.md` as the repository's ownership and safety contract.
- **No GitHub connector:** manually provide the current versions of `AGENTS.md`, `CURRENT_STATE.md`, `COACHING_PROTOCOL.md`, the active Start Card, and the active Task Card. Do not use old chat summaries as a substitute.

The tutor must follow the recovery order in Project Instructions and must not infer course progress from another branch.

## 3. Install the environment

Follow the OS-specific commands in [ENVIRONMENT.md](docs/learning/ENVIRONMENT.md). The course is CPU-first; no GPU is required to begin C01–C04.

The declared dependency ranges are intentionally broad enough for supported platforms. The compatibility matrix distinguishes the source seed's verified environment from platforms that still need local validation.

## 4. Verify the dense seed

After activating the virtual environment:

```bash
python -m pytest -q tests/
python -m compileall -q src
python -m msa_lab.training.cli --config configs/dense_smoke.json
```

The first command checks the stable dense baseline. The second checks Python source compilation. The third runs a small CPU training smoke test.

Then verify that all chapter contracts import and collect, and that the C01 starter interface reaches its intentional placeholder:

```bash
python -m pytest --collect-only -q learning_tasks/phase1/
python scripts/check_starter_skeleton.py
```

The collection command must discover all four acceptance suites without executing them. The skeleton check must confirm that all five public Phase 1 functions (two C01 functions plus C02, C03, and C04) still begin with their intentional `NotImplementedError` placeholders.

## 5. Begin P1-C01

Open the C01 Start Card and begin with its first teaching topic. The tutor should teach the required mechanism before asking you to implement it. Do not open later hints or acceptance assertions as a substitute for the lesson.

## 6. Ownership and expected initial state

The four files below are intentionally incomplete:

- `src/msa_lab/contracts/support.py`;
- `src/msa_lab/reference/masked_dense.py`;
- `src/msa_lab/reference/gathered_sparse.py`;
- `src/msa_lab/reference/gathered_sparse_backward.py`.

They must import and expose their public interfaces, but their function bodies initially raise `NotImplementedError`. This is the expected starting point, not a broken installation.

The learner owns the core implementation. The tutor may explain mechanisms, review designs, provide minimal API examples, and help diagnose observed failures. Do not silently replace the learner's implementation with a complete solution.
