# Codex Rules

This is a learning-first MiniMax Sparse Attention repository. The codebase evolves chapter by chapter from a verified dense GQA seed toward MSA References, training integration, GPU kernels, and production-oriented mechanisms.

## Working rules

- Read the user's current task and the relevant existing code before editing.
- Make the smallest change needed for the current task.
- Preserve existing interfaces, tests, References, fallbacks, and training contracts unless the task explicitly changes them.
- Do not implement future course chapters early.
- Do not refactor unrelated code.
- Do not add dependencies, change the Python environment, or alter CUDA/PyTorch configuration without explicit permission.
- Do not weaken or delete tests merely to make a change pass.
- If semantics, tensor ownership, gradient ownership, numerical behavior, or scope are unclear, stop and ask instead of guessing.
- Keep CPU Reference behavior available when adding optimized or GPU-specific paths.

## Verification

Run the tests requested by the user. When no narrower command is supplied, use the repository virtual environment and start with:

```bash
.venv/bin/python -m pytest -q
```

Run GPU smoke tests, training, benchmarks, or profilers only when the task requests them. Report the exact commands and distinguish measured facts from interpretation.

## Final report

After editing, report:

- changed files;
- what was implemented;
- commands run;
- test or experiment results;
- remaining issues or unverified assumptions.

Do not commit, push, merge, tag, rewrite Git history, or change branches unless the user explicitly asks.
