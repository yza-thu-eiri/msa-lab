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

---

## P2-C01 activation-readiness findings — 2026-09-06

### Confirmed state

- Actual branch: `learn/phase2`, tracking `origin/learn/phase2`; it matches `CURRENT_STATE.md`.
- Starting worktree was clean. Only these durable planning records changed during this review.
- Phase 1 authoritative freeze: commit `26ecbf12796eb47ab65e81d8a723a72484fb367a` plus `docs/course_context/P1_C05_FREEZE.md`; no separate Gate tag.
- P2-C01 is prepared but not active in repository metadata, and `src/msa_lab/reference/index_blockmax.py` does not yet exist by design.

### Routed-contract findings

- Existing branch policy is already one cumulative branch per phase; no new chapter branch is needed.
- Frozen correctness Oracles are `support.py`, `masked_dense.py`, `gathered_sparse.py`, and `gathered_sparse_backward.py`; frozen C05 evidence includes the benchmark harness, GPU facts, profiler tables, and trace boundary.
- The prepared first C01 public interface isolates `causal_index_blockmax(q_idx, k_idx, *, block_size) -> Midx`.
- The prompt's suggested projection-first C01-A conflicts with the prepared task-card boundary: `X -> detach -> Qidx/Kidx` remains theory/final-interface context, while model-owned projection integration defaults to C03. A tiny projection wrapper is optional only after the core Reference is understood and green.
- The authoritative task-card split is C01-A exact token scoring, C01-B causal BlockMax, and C01-C explainability/learning annotation. Boundary contracts and final regression/freeze preparation can be explicit review/gate steps without turning them into separate implementation modules.
- Activation wording is duplicated across `CURRENT_STATE.md`, `CONTEXT_ROUTING.md`, `PHASE2_CODE_TASKS.md`, and the C01 task card. If activation metadata is edited, these surfaces should be synchronized so they do not contradict one another; `PATCH_GATE_P1_TO_P2-C01.md` should remain historical.

### Scope boundary

- No acceptance/debug assertions were opened.
- Future C02+ board sections, Top-k, KL, warmup, training, and kernel/scheduler work remain cold.

### Repository-layout findings

- Current Phase 2 HEAD is `f80c3f81db0fd0ff98b63eb131c3900fa4501f7f`, synchronized with `origin/learn/phase2`; `learn/phase1` remains at the recorded freeze commit.
- All eight checked C01-C05 frozen blob hashes exactly match their freeze records.
- `pyproject.toml` limits ordinary root pytest discovery to `tests/`, so Phase 2 acceptance/debug files remain explicit learning commands.
- `src/msa_lab/reference/__init__.py` is empty; the prepared module can be imported directly and no package-export edit is currently required.
- No Phase 2 zip/packet artifact exists in the repository. The locally authoritative packet is the transition patch + Phase 2 board + C01 task card; `PHASE1_SUMMARY.md` only names an external/uploaded `02_PHASE_PACKETS_P2.zip`.
- `src/msa_lab/reference/README.md` and `src/msa_lab/contracts/README.md` contain stale Phase 1 “active scaffold/task” wording that conflicts with the authoritative freeze records. They are not frozen source files, but their cleanup should be an explicit documentation sync rather than mixed silently into C01 learner code.
- Recommended future file placement: source at `src/msa_lab/reference/index_blockmax.py`; prepared acceptance/debug remain where they are; optional gate evidence may be `evidence/p2_c01_index_blockmax.md` only when the learner explicitly starts chapter closeout; new API notes go to `PYTORCH_PHASE2_NOTES.md` only when actually learned.

---

## P2-C01 activation decision — 2026-09-06

- Learner explicitly confirmed the existing `learn/phase2` cumulative-branch policy and task-card implementation boundary.
- Authorized state edits are limited to `CURRENT_STATE.md`, `CONTEXT_ROUTING.md`, `PHASE2_CODE_TASKS.md`, and `P2_C01_INDEX_BLOCKMAX_TASK.md`.
- Authorized source edit is a minimal `index_blockmax.py` scaffold for C01-A: input contract plus a learner-owned exact-token-score TODO.
- Explicitly excluded now: projection wrapper, causal mask, BlockMax, selection/Top-k, KL, training, C02+, acceptance execution, commit, and push.

### Activation/scaffold result

- All four authorized state documents consistently mark `P2-C01` active at `C01-A`; negative search found no stale inactive label within those four files.
- The scaffold enforces tensor/rank, floating dtype, same dtype/device, positive semantic dimensions, singleton shared-K head axis, and positive integer `block_size` before reaching the learner TODO.
- No token-score operation has been supplied: the scaffold contains no `einsum`, `matmul`, `bmm`, max, mask, softmax, or Top-k call.
- A valid tiny input reaches the intentional C01-A `NotImplementedError`; an invalid non-singleton Kidx head axis is rejected. Syntax compilation and diff whitespace checks pass.
- Frozen Phase 1 source/evidence hashes remain identical to their recorded freeze identities.

---

## P2-C01 完成 review 发现 — 2026-09-06

- 实际 branch 仍为 `learn/phase2`，与声明一致；本轮收口前 HEAD 仍是
  `f80c3f8`。
- learner 已将终止性未完成边界替换为 `return block_score`。
- 完成的数据流为：`scaled token score -> causal -inf mask -> 右侧 -inf
  padding -> [num_blocks, block_size] reshape -> 沿 block_size 取 max`。
- 实现保持 `[B,N,Hkv,num_blocks]` 公开输出合同；第一次 focused 执行前没有为
  获取答案而打开详细 acceptance assertions。
- learner 明确要求持久化新的教学规则：未来 course 先给输入/输出合同，再共同
  推导 semantic intermediates，不得先展示预制的多层布局。
- task card 推荐的 focused debugger 通过，随后完整 C01 debug 文件 3/3 通过。
- C01 acceptance 为 11/14 通过；3 个失败只涉及 scaffold 输入校验：两类非法
  dtype 路径的异常类型与合同不一致，Kidx singleton 轴报错缺少合同识别关键词。
  当前不关闭 C01、不准备 C02、不提交、不推送。
- 复核后确认失败来自 acceptance 对异常类型和英文报错词的过度约束，不是实现
  缺陷。测试现改为逐案例声明合理异常类型，并只匹配稳定字段名或中文语义；另
  增加 `bool block_size` 合同案例。最终 C01 acceptance 16/16 通过。
- `compileall -q src` 成功；稳定根测试 14/14 通过。
- 章节状态已同步为 `active_chapter: none`、`prepared_next_chapter: P2-C02`、
  `p2_c01: complete`、`p2_c02: design_prepared_not_active`。
- P2-C02 只新增输入/输出设计卡；由于 public function 和步骤分解尚未与 learner
  共同确认，没有创建 source、acceptance、debugger 或 scaffold。
- Phase 1 四个 correctness blobs 与四个 C05 performance/profiler evidence blobs
  均与 freeze record 的 SHA 完全一致。
- C01 completion annotation 已去除过期 TODO，并明确记录四轴语义、
  causal-before-max、partial padding 和 future-only `-inf` 原因；计算逻辑未改变。
- 最终并行验证全部成功：C01 acceptance 16/16、debug 3/3、stable 14/14、
  compileall 通过；独立循环 Oracle 覆盖 35 组 `N/block_size` 组合并全部一致。

---

## P2-C02 gate findings — 2026-09-07

- `selection.py` 已实现 minimal validation、local `+inf` ranking、stable relevance
  sort、`-inf` validity、`Nb` sentinel canonicalization 与最终返回。
- 手算样例覆盖 early query、local inclusion、tie 和 canonical `-1` tail；输出符合
  `[B,N,Hkv,k]` / `[B,N,Hkv]`。
- `compileall -q src` 与现有根测试 14/14 已通过，但仓库尚无可发现的 C02 专项
  acceptance，因此还不能宣告正式 gate。
- 官方 MiniMax MSA 公开 kernel 不使用全量 stable relevance sort；本仓库
  `stable=True` 是为了落实当前明确的“小 block ID tie-break”Reference 合同。
- 新增 C02 debug 3 项与 acceptance 11 项；首次运行全部通过，没有发现 learner
  selection 算法 blocker。
- acceptance 的独立 Oracle 不调用被测 Tensor sort/scatter/masked-fill 路径，且
  Phase 1 compatibility 用真实 `validate_fixed_block_ids` 与
  `block_ids_to_group_mask` 验证。
- geometry matrix 扩展到 8 组 `N/block_size/k`，最终 C02 acceptance 为 19/19。
- 上游 C01 debug 3/3、acceptance 16/16、根回归 14/14 与 compileall 全部通过；
  Phase 1 frozen source/evidence 和 C01 Reference 均未修改。
- C02 已达到 evidence gate；根据课程状态规则，completion metadata 等待 learner
  确认，且不会自动激活 C03。
- 最终 evidence review 修正了一个只观察 local、却命名为 group-independent 的
  debug fixture；修正后两个 Hkv group 在相同 query 上分别选择不同 non-local
  block，C02 debug+acceptance 合并为 22/22 通过。
- learner 已明确确认关闭 P2-C02 并授权 commit/push；四个权威状态面已同步为
  `p2_c02_complete`、无 active chapter，P2-C03 继续保持 cold。
