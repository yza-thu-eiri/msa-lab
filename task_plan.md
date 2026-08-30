# Task Plan: MSA Lab persistent repository work

## Goal

维护可跨 Codex 会话恢复的仓库计划、发现和进度记录；当前目标是在不启动
P2-C01 的前提下，同步 `learn/phase2`、纳入 Phase 1 retrospective 和项目级
skills，并形成一个可审阅、可推送的文档/工具提交。

## Current Phase

Phase 2 repository synchronization

## Current work

### Phase A: Inspect and synchronize remote Phase 2

- [x] Confirm `learn/phase1` matched its declared state
- [x] Fetch and inspect `origin/learn/phase2`
- [x] Create local tracking branch `learn/phase2`
- [x] Confirm the checked-out Phase 2 branch matches `CURRENT_STATE.md`
- **Status:** complete

### Phase B: Track durable local artifacts

- [x] Keep `task_plan.md`, `findings.md`, and `progress.md` as repository artifacts
- [x] Add the detailed Phase 1 learner retrospective
- [x] Vendor the locally used portable skills under `.agents/skills/`
- [x] Pin Python/PyTorch/dev dependencies and generate `uv.lock`
- [x] Add a new-device workspace bootstrap contract
- [x] Validate skill structure, paths, scripts, and file modes
- **Status:** complete

### Phase C: Verify and publish

- [x] Review the complete diff and confirm frozen Phase 1 surfaces are unchanged
- [x] Run documentation/skill/environment validation and the stable test suite
- [x] Commit the artifact bundle on `learn/phase2` (`4f9a81a`)
- [x] Push `learn/phase2` to `origin`
- [x] Remove fully merged legacy local chapter branches
- **Status:** complete

## Historical completed plan — C01–C04 naming and region refactor

### Phase 1: Discover checkpoint boundaries and current names

- [x] Read C01–C04 task cards and source computation sections
- [x] Record exact region boundaries and rename map
- **Status:** complete

### Phase 2: Refactor C01

- [x] Add checkpoint regions
- [x] Rename metadata rows explicitly and use `support` for the returned mask
- **Status:** complete

### Phase 3: Refactor C02

- [x] Add checkpoint regions
- [x] Rename global grouped tensors to `*_grouped`
- **Status:** complete

### Phase 4: Refactor C03

- [x] Add checkpoint regions
- [x] Apply `*_grouped`, `*_row`, and `*_selected`
- **Status:** complete

### Phase 5: Refactor C04

- [x] Add regions for the current A/B implementation and future checkpoint boundaries
- [x] Preserve learner-owned gradient formulas
- **Status:** complete

### Phase 6: Verify

- [x] Search for stale names and unmatched region markers
- [x] Run compile and completed-upstream tests plus the focused C04 debugger
- [x] Report expected C04 `NotImplementedError` separately from regressions
- **Status:** complete

## Decisions Made

| Decision | Rationale |
|---|---|
| Use `# region <checkpoint>` and `# endregion` | VS Code/Python-compatible folding syntax requested by the learner |
| Keep `selected_indices` as an idiomatic exception | `indices_selected` is less readable |
| Do not force `_grouped` onto metadata/support tensors | They are inherently indexed by Hkv, not Hq views split into Hkv/G |
| Make regions follow task-card checkpoints | Keeps code folding aligned with the course structure |
| Split C04-A2 into setup and row-replay regions | Avoids a region crossing indentation while B runs in the same loop |
| Use a short test-only region for C03-E | Makes the course checkpoint visible without inventing implementation code |

## Errors Encountered

| Error | Attempt | Resolution |
|---|---:|---|
| Previously reported `/usr/bin/ruby` path was absent in the current execution environment | 2 | Abandon Ruby validation; use `.venv` standard-library checks tailored to required skill fields |
| Combined temp smoke-test command was rejected because it included cleanup via `rm -rf` | 1 | No command ran; rerun the smoke test without inline deletion and leave the isolated `/tmp` directory for system cleanup |
| Dependency-free validation could not resolve `ruby` from PATH | 1 | Retry with the previously discovered absolute path; otherwise use a standard-library-only parser |
| Initial bootstrap `apply_patch` was rejected because one added line lacked a patch prefix | 1 | No partial write occurred; split the patch and reapplied it correctly |
| `.venv/bin/python -m pip freeze` failed because the environment has no pip | 1 | Do not mutate `.venv`; inspect packages with `importlib.metadata` and identify the actual environment manager |
| Skill `quick_validate.py` failed because `.venv` lacks PyYAML | 1 | Do not alter the environment; use dependency-free YAML/frontmatter checks and direct script smoke checks |
| C02 stale-name `rg` matched prose words in comments | 1 | Resolved with assignment-only search; C01+C02 acceptance passed |
| Global stale-name audit matched `masked_fill(mask=...)` keyword | 1 | Resolved with per-file legacy-name checks; global audit passed |
