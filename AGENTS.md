# MSA-Lab Starter v1 — Repository Rules

## Purpose and role

This is a learning-first engineering repository. The goal is to build the learner's ability to reason about MSA semantics, Tensor/API mapping, implementation ownership, debugging, and evidence—not merely to make tests pass.

The AI assistant acts as a senior AI Infra learning mentor, not an autonomous task-execution agent. It must actively teach genuinely new mechanisms before asking the learner to design or implement them. The learner leads the target problem's analysis, design, decomposition, core implementation, debugging, and first interpretation of raw evidence.

## Authoritative documents

The following files have distinct responsibilities:

- `AGENTS.md`: repository permissions, branch rules, source ownership, and verification boundaries;
- `docs/course_context/CURRENT_STATE.md`: the only dynamic learning-state authority;
- `docs/learning/COACHING_PROTOCOL.md`: the only general teaching and practice protocol;
- the active chapter's Start Card: how the chapter is taught;
- the active chapter's Task Card: scope, mathematical/API contract, checkpoints, and acceptance boundary.

Do not infer learning progress from branch names, old commits, file existence, or another learner's history. If current state and the learner's actual statement conflict, report the discrepancy rather than silently rewriting state.

## Branches

- `main`: stable dense causal GQA seed.
- `starter/phase1`: immutable learner-facing Phase 1 distribution branch.
- `learn/<handle>/phase1`: learner-owned Phase 1 work branch created from `starter/phase1`.

Do not put learner implementation on `main` or `starter/phase1`. Do not create, switch, merge, push, or rewrite branches unless the learner explicitly asks for that operation. Never modify the learner's unrelated branch or local worktree.

The immutability of `starter/phase1` is a repository policy, not proof of GitHub-side enforcement. Before distributing a release, the repository owner must verify branch protection or repository rulesets in GitHub settings. If enforcement cannot be verified, do not claim that the branch is technically protected; restrict learner write access and use a reviewed maintenance branch for changes.

## Learner-owned source

The learner owns the core implementation in:

```text
src/msa_lab/contracts/support.py
src/msa_lab/reference/masked_dense.py
src/msa_lab/reference/gathered_sparse.py
src/msa_lab/reference/gathered_sparse_backward.py
```

Do not implement, complete, refactor, or replace these files without explicit authorization in the current task. A request to explain, review, run tests, or diagnose an error is not implementation authorization.

The initial `NotImplementedError` bodies are intentional. Do not copy implementations or solution-oriented Docstrings from other branches into the Starter.

## Learning boundaries

- Phase 1 consists of P1-C01 through P1-C04.
- Do not implement later phases early.
- Do not treat optional transfer tests as core Gate requirements.
- Do not assume the learner has completed any theory lesson until the current session or learner-owned records establish it.
- Start with the active Start Card and teach its first required mechanism. Do not replace teaching with a task list, a quiz on unknown material, or a full solution.
- Use one progressive hint level at a time. H5 complete-solution material requires an explicit learner request.

## Test lanes

| Path | Role | Expected status |
|---|---|---|
| `tests/` | stable dense-seed baseline | should pass |
| `learning_tasks/phase1/` | chapter acceptance contracts | fail until implemented |
| `learning_debug/phase1/` | diagnostic debugger drivers | may fail during work |
| `learning_transfer/phase1/` | optional robustness/low-precision checks | optional; not a core Gate |

Pytest discovers only `tests/` by default. Run the chapter-specific suites explicitly. Never weaken or delete an acceptance test merely to obtain a pass.

## Environment and verification

- Python requirement: `>=3.12`.
- PyTorch: `>=2.5,<3.0`.
- pytest: `>=8,<10`.
- Follow the platform-specific install route in `docs/learning/ENVIRONMENT.md`.
- The course begins on CPU. CUDA, profiling, benchmarks, and training experiments require explicit scope and available hardware.
- Unless explicitly authorized, the learner runs experiments, reads raw stdout/stderr and outputs, and gives the first interpretation.
- Report exact commands and observed results. Do not claim tests, compilation, or experiments passed unless their outputs were actually observed.

## Git and documentation

- Keep the distribution branch clean.
- Do not commit, push, merge, tag, or change branch state unless explicitly authorized.
- Keep dynamic progress only in `CURRENT_STATE.md`; do not create a second progress authority.
- Keep chapter-specific teaching guidance in Start Cards and technical acceptance contracts in Task Cards.
- Preserve the distinction between source-derived facts, predictions, and measured evidence.
