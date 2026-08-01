# First Codex Session Prompt — Active P1-C02

After pulling branch `learn/p1-c01-c02`, open a new Codex thread at the repository root and paste:

```text
We are starting the complete P1-C02 masked-dense GQA Oracle task on branch `learn/p1-c01-c02`.

Do not edit files or switch branches yet.

First run `git branch --show-current` and compare it with the branch declared in `docs/course_context/CURRENT_STATE.md`. The expected branch is exactly `learn/p1-c01-c02`. If they differ, stop and report the mismatch; do not switch automatically.

Then read, in order:
1. `AGENTS.md`
2. `docs/course_context/CURRENT_STATE.md`
3. `docs/course_context/CONTEXT_ROUTING.md`
4. `docs/learning/COACHING_PROTOCOL.md`
5. `docs/learning/PHASE1_CODE_TASKS.md`
6. `docs/learning/P1_C02_MASKED_DENSE_TASK.md`
7. `src/msa_lab/reference/masked_dense.py`
8. `src/msa_lab/contracts/support.py` only as the completed upstream C01 contract

Do not open hint files. Do not read detailed C02 acceptance-test assertions before my first meaningful implementation attempt unless I explicitly ask or an observed failure requires one specific assertion.

The webpage theory for C02 is complete. I already understand Q/K/V/O/LSE shapes, contiguous Hq-to-Hkv grouping, support-mask mapping, `-inf` masking, key-axis softmax/logsumexp, C01 empty-support rejection, O/LSE semantics, and Oracle independence/property testing. Do not restart the whole theory lesson unless I ask.

The entire C02 chapter is assigned locally, covering checkpoints A-E. Do not reduce the assignment to only raw dense scores, but work checkpoint by checkpoint under the learner-first protocol. Do not enter P1-C03.

Before editing, report:
1. branch and active gate;
2. whether repository state consistently marks C01 complete and C02 active;
3. the full C02 A-E problem map in compact form;
4. the exact learner-owned file and read-only evidence files;
5. confirmed code evidence versus unverified behavior;
6. the smallest fresh command that should preserve C01 evidence before C02 work;
7. the first C02-A reasoning question I should answer;
8. one deferred production concern.

Do not modify code, provide a complete replacement function, update progress files, commit, push, or merge in this first response.
```

## Local pull

From an existing checkout:

```bash
git fetch origin
git switch learn/p1-c01-c02
git pull --ff-only origin learn/p1-c01-c02
```

If the working tree contains local changes, inspect them before switching or pulling; do not discard them automatically.
