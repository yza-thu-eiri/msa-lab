# First Codex Session Prompt — Active P1-C03

After pulling branch `learn/phase1`, open a new Codex thread at the repository root and paste:

```text
We are starting the complete P1-C03 gathered sparse GQA Reference task on branch `learn/phase1`.

Do not edit files or switch branches yet.

First run `git branch --show-current` and compare it with the branch declared in `docs/course_context/CURRENT_STATE.md`. The expected branch is exactly `learn/phase1`. If they differ, stop and report the mismatch; do not switch automatically.

Then read, in order:
1. `AGENTS.md`
2. `docs/course_context/CURRENT_STATE.md`
3. `docs/course_context/CONTEXT_ROUTING.md`
4. `docs/learning/COACHING_PROTOCOL.md`
5. `docs/learning/PHASE1_CODE_TASKS.md`
6. `docs/learning/P1_C03_GATHERED_REFERENCE_TASK.md`
7. `src/msa_lab/reference/gathered_sparse.py`
8. `src/msa_lab/contracts/support.py` only as the completed C01 contract
9. `src/msa_lab/reference/masked_dense.py` only as the completed C02 semantic Oracle

Do not open hint files. Do not read detailed C03 acceptance-test assertions before my first meaningful implementation attempt unless I explicitly ask or an observed failure requires one specific assertion.

The webpage theory for C03 is complete. I understand that C03 gathers only effective selected-token K/V rows, that row support is logically ragged, and that this transparent Python-loop Reference is not the production GPU execution path. Do not restart the full theory lesson unless I ask.

The entire C03 chapter is assigned locally, covering checkpoints A-E. Do not reduce the assignment to only `torch.nonzero`, but work checkpoint by checkpoint under the learner-first protocol. Do not enter P1-C04, padded/vectorized surrogates, packed schedulers, Triton/CUDA, backward, or partial combine.

Hard source-edit rule: unless I explicitly authorize a source edit, review and coach only. Do not modify `src/msa_lab/reference/gathered_sparse.py` in the first response.

Before editing, report:
1. branch and active gate;
2. whether repository state consistently marks C01/C02 complete and C03 active;
3. the compact C03 A-E problem map;
4. the exact learner-owned file and read-only evidence files;
5. confirmed upstream evidence versus unverified C03 behavior;
6. the smallest fresh command that preserves C01/C02 evidence;
7. the first C03-A reasoning question I should answer;
8. one deferred production concern.

Do not modify code, provide a complete replacement function, update progress files, commit, push, or merge in this first response.
```

## Local pull

From an existing checkout:

```bash
git status
git fetch origin
git switch learn/phase1
git pull --ff-only origin learn/phase1
```

If the working tree contains local changes, inspect them before switching or pulling; do not discard them automatically.

After migration, remove stale local tracking branches only after confirming `learn/phase1` is checked out and clean:

```bash
git branch -D learn/p1-c01-c02 learn/p1-c03-c04
git remote prune origin
```
