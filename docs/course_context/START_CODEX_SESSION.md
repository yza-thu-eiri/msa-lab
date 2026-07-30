# First Codex Session Prompt

Paste the following into a new Codex thread opened at the repository root:

```text
Do not edit any files.

First read AGENTS.md and docs/course_context/CURRENT_STATE.md.
Then follow docs/course_context/CONTEXT_ROUTING.md and inspect only the context required for the current checkpoint on branch learn/p1-c01-c02.

Report:
1. the instruction files that are active;
2. the current phase, nodes, checkpoint, objective, and exclusions;
3. the exact task cards, source files, and tests you inspected;
4. what actions are forbidden before I say “开始落地”;
5. which parts of P1-C01 are confirmed complete in code and which remain pending;
6. why P1-C02 must remain blocked until the P1-C01 exit criteria pass;
7. the next smallest coherent exercise and its narrow validation command.

Do not inspect future phases. Do not change code. Do not infer test results.
```

A correct response should identify the current C01/C02 branch, treat C01 as the immediate dependency, preserve the learning-first boundary, and avoid generating a complete implementation prematurely.
