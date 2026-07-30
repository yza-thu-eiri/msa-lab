# First Codex Session Prompt

Paste this into a new Codex thread opened at the repository root:

```text
Do not edit files or switch branches.

First run `git branch --show-current` and compare it with the branch declared in docs/course_context/CURRENT_STATE.md. If they differ, stop and report the mismatch.

Then read AGENTS.md, docs/course_context/CURRENT_STATE.md, docs/course_context/CONTEXT_ROUTING.md, docs/learning/COACHING_PROTOCOL.md, docs/learning/PHASE1_CODE_TASKS.md, and only the active task card.

Inspect the current learner-owned source attempt. Do not open hint files. Do not read detailed acceptance-test assertions unless an already observed failure requires one specific assertion.

Report:
1. branch and current gate;
2. a compact ordered problem map;
3. confirmed code evidence versus unverified behavior;
4. only the first blocking issue in detail;
5. the smallest pytest or debugger observation that can confirm it;
6. one next refinement;
7. one deferred production concern;
8. whether this module is ready for a webpage-GPT handoff.

Do not modify code. Do not provide a full replacement function. Do not infer test results.
```
