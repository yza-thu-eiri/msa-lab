# First Codex Session Prompt — Active P1-C04

After pulling branch `learn/phase1`, open a new Codex thread at the repository
root and paste:

```text
We are starting P1-C04 numerics and manual gradients on branch `learn/phase1`.

Do not edit files or switch branches yet.

First run `git branch --show-current` and compare it with the branch declared in
`docs/course_context/CURRENT_STATE.md`. The expected branch is exactly
`learn/phase1`. If they differ, stop and report the mismatch; do not switch
automatically.

Then read, in order:
1. `AGENTS.md`
2. `docs/course_context/CURRENT_STATE.md`
3. `docs/course_context/CONTEXT_ROUTING.md`
4. `docs/learning/COACHING_PROTOCOL.md`
5. `docs/learning/PHASE1_CODE_TASKS.md`
6. `docs/learning/P1_C04_NUMERICS_GRADIENTS_TASK.md`
7. `src/msa_lab/reference/gathered_sparse_backward.py`
8. `src/msa_lab/reference/gathered_sparse.py` as the completed C03 forward
9. `src/msa_lab/contracts/support.py` as the completed C01 support contract

Do not open hint files. Do not read detailed C04 acceptance-test assertions
before my first meaningful implementation attempt unless I explicitly ask or an
observed failure requires one specific assertion.

The webpage theory handoff for C04 is complete. I understand the broad backward
chain, GQA shared K/V accumulation, softmax/LSE branching, gather scatter-add,
and the validation ladder. Do not restart the complete theory lesson. Re-derive
only the local formula needed for the checkpoint being implemented.

Hard source-edit rule: repository preparation created only the C04 scaffold,
tests, debugger drivers, task card, and routing. It did not authorize Codex to
implement the core backward. Unless I explicitly authorize a source edit, coach
and review only. Never fill in `gathered_sparse_backward.py` automatically.

The active source is:
`src/msa_lab/reference/gathered_sparse_backward.py`

The whole C04 chapter is assigned, but work checkpoint by checkpoint:
C04-A contract and forward-state replay;
C04-B output aggregation backward;
C04-C softmax plus optional LSE backward;
C04-D scaled score backward;
C04-E scatter-add and result return;
C04-F validation.

Do not enter custom autograd integration, P1-C05, vectorized/padded execution,
packed scheduling, reverse metadata, Triton/CUDA kernels, online softmax, or
partial combine.

Before editing, report:
1. branch and active gate;
2. whether repository state consistently marks C01-C03 complete and C04 active;
3. the compact C04 A-F problem map;
4. the exact learner-owned source and read-only evidence files;
5. confirmed upstream evidence versus unverified C04 behavior;
6. the smallest fresh command to run first;
7. the first C04-A reasoning question I should answer;
8. one deferred production concern.

Do not modify source, provide a complete backward, update progress files, commit,
push, or merge in this first response.
```

## Local pull

From an existing checkout:

```bash
git status
git fetch origin
git switch learn/phase1
git pull --ff-only origin learn/phase1
git branch --show-current
```

If the working tree contains local changes, inspect them before switching or
pulling; do not discard them automatically.

## First local evidence

The C04 scaffold intentionally raises `NotImplementedError`, so the focused C04
diagnostic is expected to fail until the learner begins implementation.

First preserve completed upstream evidence:

```bash
.venv/bin/python -m pytest -q learning_tasks/phase1/test_p1_c03_gathered.py
.venv/bin/python -m compileall -q src
.venv/bin/python -m pytest -q
```

Then begin C04-A with:

```bash
.venv/bin/python -m pytest -q -s learning_debug/phase1/test_p1_c04_debug_cases.py::test_debug_one_gradient_row
```
