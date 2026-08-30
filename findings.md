# Findings & Decisions

## Current repository synchronization — 2026-08-30

### Requirements

- Preserve `learn/phase1` at frozen commit `26ecbf1`.
- Track the three root planning files rather than excluding them.
- Track the detailed Phase 1 learner retrospective.
- Vendor only local skills actually used by this project and still available from a trustworthy source.
- Commit and push the bundle on `learn/phase2` without activating P2-C01.

### Findings

- Local and remote `learn/phase1` were identical before the transition.
- `origin/learn/phase2` descends directly from the Phase 1 freeze and changes only course/context documents; frozen Phase 1 code and evidence are unchanged.
- The checked-out branch is now `learn/phase2`, matching the updated `CURRENT_STATE.md`.
- Historical session evidence shows direct use of `planning-with-files`, `academic-researcher`, and a GitHub plugin skill.
- `planning-with-files` and `academic-researcher` remain locally available and contain no credentials or machine-specific paths.
- The historical GitHub skill came from a versioned plugin cache that is no longer installed. It cannot be faithfully vendored from current local state and should remain an external plugin dependency rather than be reconstructed from logs.
- Current Codex documentation specifies `$REPO_ROOT/.agents/skills` for repository-scoped skills.
- The current environment is uv-managed: uv 0.11.23, Python 3.12.13, PyTorch 2.11.0+cu128, CUDA runtime 12.8, pytest 9.1.1, and NumPy 2.5.1.
- A direct-only dependency lock drifted from the observed environment, so current transitive versions are constrained in `pyproject.toml` and resolved in `uv.lock`.
- After locking, `uv sync --extra dev --locked --dry-run` proposed only correcting stale editable project metadata from 0.1.0 to 0.2.0; the actual sync completed that correction.
- The final locked dry-run proposed no changes; Python/package/GPU identity matched the documented reference environment.
- Frozen Phase 1 source, benchmark/evidence surfaces, and `CURRENT_STATE.md` are byte-for-byte unchanged relative to `origin/learn/phase2`.
- Both vendored skill packages passed dependency-free structural validation; planning shell scripts passed syntax checks and an isolated initialization smoke test.
- Repository compileall exited successfully and the stable suite passed all 14 tests without rerunning benchmark or Profiler workloads.
- Artifact commit `4f9a81a` was published to `origin/learn/phase2`; fully merged local branches `learn/p1-c01-c02` and `learn/p1-c03-c04` were removed while their remote archives were left intact.
- A fresh clone from `origin/learn/phase2` recovered the declared branch/state, both repository skills, all three planning files, and the lockfile; `uv sync --extra dev --locked --dry-run` resolved the expected Python 3.12.13 / 36-package environment including `torch==2.11.0+cu128`.

### Decisions

| Decision | Rationale |
|---|---|
| Commit durable planning files | They preserve cross-session intent, findings, and evidence rather than serving as disposable scratch files |
| Vendor skills under `.agents/skills/` | This is the current repo-scoped auto-discovery location documented by Codex |
| Vendor two portable local skills | Their complete current sources are available and their workflows were used in this project |
| Do not recreate the missing GitHub plugin skill | Its tool dependency and exact cached source are unavailable; an invented copy would not be reproducible |
| Commit on `learn/phase2`, not `learn/phase1` | Phase 1 stays frozen; these artifacts support Phase 2 continuation |
| Track `.python-version`, `pyproject.toml`, and `uv.lock` | A new device can reconstruct the software graph without copying `.venv` |
| Document hardware/evidence limits | Equal software does not make GPU-specific C05 timings portable across devices |

---

## Requirements

- Apply the C04 naming convention consistently across C01–C04 source.
- Use Chinese learning comments.
- Use `*_grouped` for global grouped views, `*_row` for one
  `[b, query, hkv]` row, `*_selected` for tensors carrying the ragged M axis,
  and `grad_*` for intermediate gradients.
- Add `# region` / `# endregion` according to current lesson checkpoints.
- Preserve all mathematical behavior and learner-written gradient formulas.

## Research Findings

- Active branch and declared branch both equal `learn/phase1`.
- C01–C03 are completed upstream evidence; C04 is active.
- Current C04 has started C04-B with `grad_prob_selected` and
  `grad_v_selected`, while later gradient storage/checkpoints remain incomplete.
- C04 runtime after the naming/region refactor reaches the intentional
  `NotImplementedError` in both focused debugger cases; no earlier NameError or
  shape error was introduced.
- Final evidence: C01–C03 acceptance passed 43 tests; stable baseline passed 14
  tests; compileall exited successfully; every source has matched region pairs.
- Official checkpoint boundaries:
  - C01-A metadata contract; C01-B block-to-token support; C01-C causal support
    and empty rows.
  - C02-A contract/GQA view; C02-B score tensor; C02-C mask alignment;
    C02-D probability/LSE/value aggregation; C02-E model-layout restoration.
  - C03-A contract/support/grouped Q; C03-B indices/gather; C03-C selected
    attention; C03-D writeback; C03-E equivalence/properties.
  - C04-A contract/replay; C04-B output backward; C04-C softmax/LSE backward;
    C04-D scaled-score backward; C04-E gather backward; C04-F validation.

## Technical Decisions

| Decision | Rationale |
|---|---|
| Read task cards before choosing regions | Region titles must reflect actual course checkpoints, not inferred code blocks |
| Rename one source file at a time | Makes semantic-preserving review and validation tractable |
| Keep public function/return names stable | They are part of the course contract |
| C01 `rows/row` becomes `metadata_rows/metadata_row` | Bare `row` is reserved for semantic `[b,query,hkv]` rows |
| C01 `mask` becomes `support` | Aligns the producer name with C02–C04 consumers |
| C02 grouped rename map | `q_for_scores_grouped`, `k_for_scores_grouped`, `score_grouped`, `support_for_scores_grouped`, `score_masked_grouped`, `prob_grouped`, `lse_grouped`, `v_for_output_grouped`, `output_grouped` |
| C03 row rename map | `output_grouped/lse_grouped`, `q_row`, `output_row`, `lse_row`; selected tensors retain `_selected` |
| C04 region layout | A1 validation; A2 global setup; A2 row replay; B output backward; later regions added when code exists |

## Resources

- `docs/learning/PHASE1_CODE_TASKS.md`
- C01–C04 task cards under `docs/learning/`
- `src/msa_lab/contracts/support.py`
- `src/msa_lab/reference/masked_dense.py`
- `src/msa_lab/reference/gathered_sparse.py`
- `src/msa_lab/reference/gathered_sparse_backward.py`
