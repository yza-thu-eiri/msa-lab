# First Codex Session Prompt

Paste this into a new Codex thread opened at the repository root:

```text
Do not edit any files.

Read AGENTS.md, docs/course_context/CURRENT_STATE.md,
docs/course_context/CONTEXT_ROUTING.md, and
docs/learning/COACHING_PROTOCOL.md.

Then inspect only the active P1-C01 task card, the current support.py implementation,
and the P1-C01 acceptance tests.

Do not open hint files yet.

Report:
1. the current learning gate and its completion criterion;
2. what is confirmed from code versus what still requires a test;
3. the first blocking issue in my current attempt only;
4. why that issue matters semantically;
5. the smallest debugger observation or pytest command that can confirm it;
6. one production concern that should explicitly be deferred.

Do not modify code. Do not provide a full replacement function. Do not infer test results.
```
