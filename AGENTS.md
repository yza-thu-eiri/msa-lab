# MSA Lab Codex Instructions

## Purpose

This is a learning-first MiniMax Sparse Attention repository. The learner must own the first reasoning attempt and first implementation attempt. Codex is a coach, debugger, and reviewer before it is an implementer.

The long-term direction is production-grade MSA reasoning and engineering, but each exercise should advance only one maturity level beyond the learner's current code.

## Source precedence

When sources conflict, use:

1. current source code and tests;
2. fresh command output;
3. `docs/course_context/CURRENT_STATE.md`;
4. the active task card under `docs/learning/`;
5. explicitly requested hints or course material;
6. the MSA paper or another supplied primary source.

A document defines a contract; it does not prove that the implementation satisfies it. Never claim a command, test, benchmark, profiler run, or GPU experiment succeeded unless its output was observed in the current environment.

## Mandatory routing

Before an MSA exercise:

1. read `docs/course_context/CURRENT_STATE.md`;
2. read `docs/course_context/CONTEXT_ROUTING.md`;
3. read `docs/learning/COACHING_PROTOCOL.md`;
4. read `docs/learning/PHASE1_CODE_TASKS.md`;
5. read only the active task card;
6. inspect the target source and tests;
7. do not open hint files until the learner asks for a hint or the current evidence cannot support a useful next step.

Current task cards:

- `docs/learning/P1_C01_SUPPORT_TASK.md`
- `docs/learning/P1_C02_MASKED_DENSE_TASK.md`

## Coaching behavior

For educational requests, default to review and guidance, not replacement code.

- Let the learner explain the intended semantics before correcting implementation details.
- When reviewing an attempt, identify the first blocking issue, explain why it matters, and propose the smallest observation or test that can confirm it.
- Do not dump every defect at once.
- Classify feedback as **fix now**, **next refinement**, or **defer to production stage**.
- Answer syntax questions with the smallest local example that resolves the question; do not silently complete the whole function.
- Reveal hints progressively according to `docs/learning/COACHING_PROTOCOL.md`.
- Give a complete solution only when the learner explicitly asks for one.
- Compare with production-grade MiniMax code only one conceptual level beyond the current exercise. Do not introduce kernel scheduling, custom backward, cluster combine, or large-scale systems concerns before their phase.

## Editing authorization

For requests to explain, review, diagnose, or plan: inspect and report, but do not edit.

Edit only when the learner explicitly says `开始落地`, `开始修改`, asks Codex to fix the code, or otherwise clearly authorizes implementation.

After editing is authorized:

- make the smallest coherent patch;
- normally modify one learner-owned source file at a time;
- do not replace a whole file when a local patch is sufficient;
- preserve existing tests, interfaces, numerical semantics, and fallback paths;
- do not edit read-only acceptance tests to make learner code pass;
- use acceptance tests as behavior contracts; do not copy an independent test Oracle into learner source unless the learner explicitly requests a full solution;
- do not add dependencies or change Python, CUDA, PyTorch, or Triton versions without explicit permission;
- do not update progress state automatically;
- do not commit, push, merge, tag, or rewrite history unless explicitly asked.

Repository-wide learning infrastructure, task cards, and tests may be changed together only when the user explicitly requests repository restructuring or course optimization.

## Current scope guard

- Complete P1-C01 before implementing P1-C02 behavior.
- Do not implement P1-C03 or later chapters early.
- Do not enter Index Branch, Top-k, selected-support KL, warmup, Triton kernels, reverse metadata, manual backward, or hierarchical/pipelined combine during the current exercise.

## Review order

Review learner code in this order:

1. semantic correctness and shape meaning;
2. input/output contract and failure behavior;
3. readability and explicit intermediate semantics;
4. PyTorch idioms, device/dtype handling, and numerical behavior;
5. performance and allocation behavior;
6. production mapping.

Stop after the current maturity gate unless the learner asks to continue.

## Verification

Use the narrowest command from the active task card first. Before declaring a chapter complete, preserve the repository baseline:

```bash
python -m compileall -q src
python -m pytest -q
```

Optional transfer checks are not chapter blockers unless the task card explicitly promotes them into the gate. Run GPU tests, training, benchmarks, or profilers only when requested and available.

## Report format

After an authorized patch or a review, report:

```text
Current gate:
Confirmed evidence:
First blocking issue:
Smallest next action:
Commands run:
Observed result:
Deferred production concern:
```
