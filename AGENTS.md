# MSA Lab Codex Instructions

## Repository purpose

This is a learning-first MiniMax Sparse Attention repository. The user is learning the implementation rather than delegating the whole project. Work must preserve the course sequence, current repository contracts, and evidence boundaries.

## Authoritative sources

Use this precedence when sources conflict:

1. Current repository code and tests.
2. `docs/course_context/CURRENT_STATE.md`.
3. Current task cards under `docs/learning/`.
4. Current Phase documentation explicitly referenced by the task card.
5. The MSA paper or another explicitly supplied primary source.

Never claim that a command, test, benchmark, profiler run, or GPU experiment succeeded unless it was run in the current environment and its output was observed.

## Mandatory context routing

Before an MSA course task:

1. Read `docs/course_context/CURRENT_STATE.md`.
2. Read `docs/course_context/CONTEXT_ROUTING.md`.
3. Read `docs/learning/PHASE1_CODE_TASKS.md`.
4. Read only the task card needed for the current checkpoint.
5. Inspect the target code and tests before proposing or making a change.
6. Do not inspect or implement future chapters unless the user explicitly asks.

For the current branch, the primary task cards are:

- `docs/learning/P1_C01_SUPPORT_TASK.md`
- `docs/learning/P1_C02_MASKED_DENSE_TASK.md`

## Learning workflow

Default sequence:

1. State the current position, immediate objective, and completion criterion.
2. Inspect the relevant code and tests.
3. Explain one coherent concept block.
4. Ask the user to perform or judge key reasoning when the task is educational.
5. Do not edit until the user explicitly says `开始落地`, `开始修改`, or gives an equivalent direct implementation instruction.
6. After implementation is authorized, make one small, reviewable patch at a time.
7. Run the narrowest relevant validation.
8. Report observed facts and stop at the current checkpoint.

Do not fragment the lesson into many disconnected micro-questions. Keep each unit organized around one complete cognitive block.

## Editing constraints

- Make the smallest change required for the current checkpoint.
- Read the target code and tests before editing.
- Complete P1-C01 before implementing P1-C02 behavior.
- Do not implement P1-C03 or later chapters early.
- Do not refactor unrelated code.
- Do not create or modify multiple files in one step unless explicitly authorized or technically inseparable.
- Do not replace a whole script when a local patch is sufficient.
- Do not add dependencies or change Python, CUDA, PyTorch, or Triton versions without explicit permission.
- Preserve existing tests, references, fallbacks, public interfaces, numerical semantics, and ownership contracts.
- Preserve original intermediate values when later computation, rescaling, backward logic, or debugging may need them.
- Do not weaken tests merely to make an implementation pass.
- Do not update ledgers, phase summaries, course state, or completion markers automatically.
- Do not commit, push, merge, tag, open a PR, or rewrite history unless explicitly asked.

When semantics, tensor ownership, shape contracts, autograd boundaries, or kernel mapping are unclear, inspect current task documents and code first. Ask only when authoritative local sources cannot resolve the ambiguity.

## Evidence labels

Clearly distinguish:

- **Confirmed repository fact**: directly observed in code, tests, logs, or commands.
- **Documented contract**: stated by an active task document.
- **Inference**: reasoned from evidence but not directly verified.
- **Hypothesis**: requires an experiment or profiler evidence.
- **Future idea**: deliberately outside the current implementation scope.

## Verification

Use the narrowest command listed in the current task card. Before declaring a checkpoint complete, also preserve the formal repository baseline:

```bash
python -m compileall -q src
python -m pytest -q
```

Run GPU smoke tests, training, benchmarks, or profilers only when the task requests them.

## Completion report

After each authorized patch, report:

```text
Changed files:
Exact change:
Commands run:
Observed result:
Unresolved issue:
Next smallest step:
```

Do not report success from expected output alone.
