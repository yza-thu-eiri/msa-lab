# Progress Log

## 会话：2026-09-13 — C03 深度复盘 / production shadow / C04 准备

- **状态：** 收尾文档已创建；C04 继续 prepared/not active。
- 已复核 learner C03、seed model shell、C03/C04 course contract 与 production guardrails。
- 已创建 `docs/learning/P2_C03_CLOSURE_AND_C04_BRIDGE.md`，按“模块问题、ownership、
  两分支、公共 metadata、Main、evidence”回顾整个 C03 学习过程。
- 文档对照了 learner Reference 与成熟 `cfg/factory/backend/output/aux` shell，明确
  高级结构的价值是稳定替换边界，不是改变 attention 数学。
- 已于 2026-09-13 只读核对官方 `MiniMax-AI/MSA` 当前 `main` commit
  `80434d7f...`；记录了 SM100 csrc/CuTe-DSL、q2k -> k2q CSR/schedule、sparse Main、
  paged/quantized support 与本地 A4000 不可执行边界。
- 已建立 C04 bridge：只暴露离散 Top-k 无直接梯度这一核心缺口、teacher/student 问题图
  和下一次共同推导的四个问题；未实现 KL、detach probe 或训练逻辑。
- 已将 closure 文档链接进 `CURRENT_STATE`、`CONTEXT_ROUTING` 与 Phase 2 board。
- 最终验证通过：C03 debug 2/2、`compileall src`、`git diff --check`、closure 链接与
  state assertions、六份 frozen source diff audit；未修改 learner runtime/frozen source。
- 推送前完整回归再次确认：Phase 1 + Phase 2 `106/106`、stable baseline `14/14`，
  合计 `120/120`，均观察到 exit code 0。


## 会话：2026-09-13 — P2-C03 完成 / FORWARD HALF CLOSED

- **状态：** P2-C03 complete；P2-C04 prepared/not active。
- learner 明确选择边写边推导，而不是先完成整份顶层设计。
- learner 已亲手完成 `src/msa_lab/model/msa_attention.py`：Main/Index projections、
  stopgrad、C01/C02、fixed control、frozen Main、O/LSE、`o_proj` 与 aux。
- 已新增 Codex-assisted C03 debug tests：real-to-fixed 精确重放，以及 all-visible sparse
  对 dense 的 output/LSE 差分；2/2 passed。
- 观察到 all-visible output max abs diff `4.47e-8`、LSE `2.38e-7`。
- 上游证据通过：P2-C01/C02 41/41、Phase 1 63/63、stable baseline 14/14；compileall、
  `git diff --check` 与 frozen source audit 均通过。
- complexity ledger 已复盘：`Index ~ Hkv*didx*N^2`，
  `Main ~ 4*Hq*D*N*k*Bk`；不将其解释为 GPU benchmark。
- 已明确标记 `FORWARD HALF CLOSED`；下一步只有 learner 明确开始时才激活 P2-C04。


## 会话：2026-09-12 — Dense Core 源码对照课程落地

- **状态：** 六课与 Foundation dense 学习收口 complete；P2-C03 prepared、尚未激活。
- 已确认 branch `learn/phase2` 与更新后的 `CURRENT_STATE.md` 一致。
- 已创建 `FOUNDATION_DENSE_SOURCE_READING_GUIDE.md`，固定外到内调用链、每轮讲解模板、
  deferred 边界和学习验收。
- 已创建 `FOUNDATION_DENSE_SOURCE_DIFF_LEDGER.md`，按 SAME/EQUIVALENT/API/LOGIC/STATE/
  EXECUTION 分类 seed/candidate 差异。
- 已将两份文档链接进 Foundation task card；未修改 runtime、candidate、frozen
  Reference 或 `CURRENT_STATE.md`。
- 第 1 课已从训练/生成最小调用约束逐行读完 `TinyCausalLM`；learner 已确认主要
  结构差异是 `cfg` 封装与外部 `model.cfg` 合同。
- 第 2–3 课已完成 `TransformerBlock` 与 `CausalGQAAttention` 对照；learner 已确认
  backend 是 factory 在构造期创建并保存的 callable instance。
- 第 4 课已完成 seed `repeat_interleave + SDPA` 与 learner `[Hkv,G]` broadcast +
  explicit attention 的数学、layout、dtype 和执行差异对照。
- 第 5–6 课已完成 FFN 模块树/state key 与 `AttentionOutput -> LMOutput` 返回链复盘。
- 已明确本轮不替换 active runtime；future reopen map 已写入 task、guide、routing 与
  `learning_scratch/README.md`。
- 验证通过：六课均为 complete，`CURRENT_STATE` 为 P2-C03 prepared/not active，
  文档链接存在，`git diff --check` 通过，`src/tests/learning_tasks/learning_debug` 零 diff。
- 已清理 `learning_scratch/__pycache__/`；四个 learner candidate 均保留。
- 下一步：learner 下次确认后恢复 P2-C03 顶层设计；不自动创建 C03 source/tests。


## 会话：2026-09-09 — Foundation Interlude / 代码所有权落地

- **状态：** F0 准备完成，等待 learner 开始全链路阅读。
- 已只读审计 seed commit、模块历史、Phase 1 handoff、课程 guardrails 与当前 P2 状态。
- 已根据 learner 的明确授权建立：
  - `docs/course_context/CODE_OWNERSHIP_AND_REPLACEMENT_PLAN.md`；
  - `docs/learning/FOUNDATION_INTERLUDE_DENSE_REBUILD_TASK.md`。
- 已同步 `CURRENT_STATE.md`、`CONTEXT_ROUTING.md`、Phase 2 board、guardrails 和
  learner profile，使 C03 明确等待 Foundation Interlude 完成。
- 未修改任何 `src/` Python runtime、frozen Reference、测试、环境或 Git 分支。
- 下一步：与 learner 完成 F0 的 `input_ids -> loss` shape/consumer/gradient ledger，
  再共同确定 F1 dense backend 的完整 scaffold。
- 一次 read-order 同步补丁因旧 wording 未命中而未执行；确认无部分写入后，已改用
  实际段落的窄补丁。
- 最终文档一致性检查：`git diff --check` 通过；`CURRENT_STATE.md` 与
  `CONTEXT_ROUTING.md` 都将 Foundation Interlude 放入默认 read order。未运行 Python
  测试，因为本轮没有改动 runtime 或测试源码。

## 会话：2026-09-09 — F0 全链路阅读开始

- **状态：** 进行中。
- 已确认 branch/state/worktree，并只读 `TinyCausalLM`、`ModelConfig`、attention
  contract 与 dense backend。
- 第一个已确认边界：`input_ids [B,T]` 经 token/position embedding 变为
  `x [B,T,d_model]`；block 外不出现 head axes，attention 内才生成 Q/K/V。
- 未修改 Python source 或运行测试；下一步与 learner 建立 embedding 到第一个
  TransformerBlock 的 shape/consumer/gradient ledger。

## 会话：2026-09-08 — P2-C03 顶层设计启动

- **状态：** 进行中
- 本轮重新读取 branch guard、routing 与 learner profile，确认继续沿用已有顶层调查，
  不将“开始学习”扩大解释为 learner-owned 源码编辑授权。
- 已确认 `learn/phase2` 与 `CURRENT_STATE.md` 一致，C01/C02 gate 已关闭，C03 cold。
- 已读取 context routing 与 learner profile，确认先做 integration map 和共同分解。
- 已读取 coaching protocol 与 Phase 1 -> Phase 2 transition contract，确认 C03 的
  top-down gate 与单层/Reference/非生产边界。
- 已读取 Phase 2 overview 与 C03 章节概览；没有读取 C04+ 详细章节或 acceptance。
- 已重新确认 C03 exit：learner 需要能画出单层系统、标注 tensor consumer、定位
  集成代码、解释复杂度账本，并把故障归因到 Index/Selection/Main。
- 已定位 C03 可用的仓库集成表面，并确认当前尚无 C03 task/source/test artifacts。
- 已完成 `TinyCausalLM -> TransformerBlock -> CausalGQAAttention -> backend` 的只读
  integration map；下一步读取冻结 Main 与 C01/C02 的精确调用合同。
- 已复核当前 backend/config 边界：dense backend 保持纯 Q/K/V execution，C03 需要
  共同决定 routing orchestration 与 sparse Main adapter 的职责分离。
- 已读取 frozen gathered Main 与 C01/C02 public contracts，确认三者可以在 attention
  module 层闭合，而无需改写 Phase 1 Reference。
- 已核对 support contract 与现有 model/backend tests，确认 residual/FFN/LM 路径可
  保持不变，C03 的核心集成边界位于 attention module 与 Main execution adapter。
- 顶层只读调查阶段完成；未读取 C03 acceptance、未运行测试、未修改 learner-owned
  source。下一步由 learner 参与确定 parameter ownership / orchestration / execution
  三类职责的边界，再固化 semantic intermediates。
- 尚未读取 C03 acceptance assertions、尚未检查/修改 C03 learner source、尚未运行测试。


## Session: 2026-08-30 — Phase 2 repository synchronization

### Phase A: Remote inspection and branch transition

- **Status:** complete
- Actions taken:
  - Confirmed local `learn/phase1` matched `origin/learn/phase1` and its declared course state.
  - Fetched remote refs and verified `origin/learn/phase2` descends from the frozen Phase 1 commit.
  - Verified the Phase 2 remote did not change frozen C01-C05 source/evidence surfaces.
  - Created local `learn/phase2` tracking `origin/learn/phase2`.
  - Re-read the Phase 2 default context and confirmed P2-C01 remains prepared, not active.
- Files modified: none during branch transition.

### Phase B: Durable artifacts and project skills

- **Status:** complete
- Actions taken:
  - Added `docs/course_context/PHASE1_LEARNING_RETROSPECTIVE.md` as the detailed dialogue-evidence source behind the Phase 2 learner profile.
  - Confirmed the three root planning files should be tracked and updated them without deleting their historical record.
  - Consulted current Codex skill documentation and selected `.agents/skills/` as the repository scope.
  - Vendored `planning-with-files` and `academic-researcher` from their available local sources.
  - Recorded the unavailable historical GitHub plugin skill as an external dependency boundary.
  - Captured the uv/Python/PyTorch/CUDA/pytest/NumPy reference environment.
  - Pinned direct and observed transitive versions and generated `uv.lock` against the official PyTorch CUDA 12.8 index.
  - Synchronized the editable project metadata from 0.1.0 to 0.2.0 without changing runtime dependency versions.
  - Added a new-device bootstrap and linked it from the README.
  - Validated skill frontmatter, required paths, executable modes, shell syntax, and isolated planning-file initialization.
- Files created/modified:
  - `docs/course_context/PHASE1_LEARNING_RETROSPECTIVE.md`
  - `task_plan.md`
  - `findings.md`
  - `progress.md`
  - `.agents/skills/academic-researcher/`
  - `.agents/skills/planning-with-files/`
  - `.python-version`
  - `pyproject.toml`
  - `uv.lock`
  - `docs/course_context/WORKSPACE_BOOTSTRAP.md`
  - `README.md`

### Phase C: Verification, commit, and push

- **Status:** complete
- Actions taken:
  - Confirmed the frozen Phase 1 source/evidence surfaces and `CURRENT_STATE.md` are unchanged.
  - Confirmed `uv sync --extra dev --locked --dry-run` would make no changes.
  - Verified the recorded Python, package, CUDA runtime, GPU, and compute capability identity.
  - Ran compileall successfully and passed the stable pytest suite (14/14).
  - Committed the reproducible workspace bundle as `4f9a81a` and pushed it to `origin/learn/phase2`.
  - Deleted the fully merged local `learn/p1-c01-c02` and `learn/p1-c03-c04` branches; remote archival refs were not changed.
  - Performed a fresh remote clone smoke test and confirmed the branch/state, repository skills, planning memory, lockfile, and locked environment installation plan all restore correctly.

---

## Session: 2026-08-26

### Phase 1: Discovery

- **Status:** complete
- Actions taken:
  - Confirmed branch guard: `learn/phase1` matches `CURRENT_STATE.md`.
  - Captured naming and region requirements.
  - Created file-backed plan before multi-file edits.
  - Read the C01–C04 task cards and mapped official checkpoint boundaries.
  - Inspected all four source computation paths and recorded rename/region maps.
- Files created:
  - `task_plan.md`
  - `findings.md`
  - `progress.md`

### Phase 2: C01 refactor

- **Status:** complete
- Actions taken:
  - Added C01-A/C01-B/C01-C region markers (3 matched pairs).
  - Renamed flattened metadata rows explicitly.
  - Renamed the returned boolean mask to `support`.
- Files modified:
  - `src/msa_lab/contracts/support.py`

### Phase 3: C02 refactor

- **Status:** complete
- Actions taken:
  - Added C02-A through C02-E region markers (5 matched pairs).
  - Renamed global grouped intermediates with `_grouped` suffix.
  - Preserved public `output/lse` result names.
- Files modified:
  - `src/msa_lab/reference/masked_dense.py`

### Phase 4: C03 refactor

- **Status:** complete
- Actions taken:
  - Added C03-A, B, C, D1, D2, E regions (6 matched pairs).
  - Renamed global storage to `output_grouped/lse_grouped`.
  - Renamed current-row tensors to `q_row/output_row/lse_row`.
  - Preserved M-axis tensors as `*_selected`.
- Files modified:
  - `src/msa_lab/reference/gathered_sparse.py`

### Phase 5: C04 refactor

- **Status:** complete
- Actions taken:
  - Normalized C04-A1, A2-global, A2-row, and C04-B regions (4 matched pairs).
  - Preserved learner-written C04-B formulas.
  - Confirmed focused debugger reaches only the intentional `NotImplementedError`.
- Files modified:
  - `src/msa_lab/reference/gathered_sparse_backward.py`

### Phase 6: Verification

- **Status:** complete
- Actions taken:
  - Confirmed matched region pairs: C01 3, C02 5, C03 6, C04 4.
  - Confirmed no legacy assignment names remain.
  - Ran C01–C03 acceptance, compileall, stable baseline, and focused C04 debugger.

## Test Results

| Test | Expected | Actual | Status |
|---|---|---|---|
| C01 acceptance | 20 tests pass | `.................... [100%]` | pass |
| C01+C02 acceptance | 32 tests pass | `................................ [100%]` | pass |
| C01–C03 acceptance | 43 tests pass | `........................................... [100%]` | pass |
| C04 focused debugger | Intentional incomplete boundary | 2 failures at `NotImplementedError`; no earlier error | expected incomplete |
| Final C01–C03 acceptance | 43 tests pass | `........................................... [100%]` | pass |
| Final compileall | Exit 0 | No output, exit 0 | pass |
| Stable baseline | 14 tests pass | `.............. [100%]` | pass |

## Error Log

| Error | Attempt | Resolution |
|---|---:|---|
| The previously detected `/usr/bin/ruby` executable was not present | 2 | Stopped the Ruby route and used `.venv` standard-library validation |
| Frontmatter validation could not resolve `ruby` from the login-shell PATH | 1 | Switched to the discovered absolute executable path or a standard-library fallback |
| Bootstrap documentation patch was rejected for one malformed add-file line | 1 | Confirmed no partial write; split and reapplied the patch correctly |
| `.venv` has no pip, so `pip freeze` was unavailable | 1 | Preserved the environment; switched to `importlib.metadata` and environment-manager inspection |
| Vendored skill validator raised `ModuleNotFoundError: yaml` | 1 | Preserved `.venv`; replaced with dependency-free structural checks and direct script smoke checks |
| Combined temp smoke-test command was rejected for containing `rm -rf` cleanup | 1 | No subcommand ran; reran safely without deletion and the isolated smoke test passed |
| C02 stale-name search matched `scores/LSE` in comments | 1 | Used assignment-only search; acceptance passed without source rollback |
| Global stale-name search matched `masked_fill(mask=...)` | 1 | Replaced global generic pattern with per-file legacy-name checks |

## 5-Question Reboot Check

| Question | Answer |
|---|---|
| Where am I? | Complete |
| Where am I going? | Return to learner for C04-B continuation |
| What's the goal? | Consistent naming and checkpoint regions without logic changes |
| What have I learned? | See `findings.md` |
| What have I done? | Refactored C01–C04 naming/regions and verified completed gates |

---

## Session: 2026-09-06 — P2-C01 activation-readiness review

### Discovery and alignment

- **Status:** complete
- Verified `learn/phase2` matches the declared branch and recorded that the starting worktree was clean.
- Read the routed context through the transition patch, both Phase 1 freeze records, the compact handoff, frozen GPU facts, Phase 2 overview/C01 board section, and the complete C01 task card.
- Did not inspect detailed acceptance/debug assertions or any future chapter section.
- Verified that the first prepared Reference intentionally starts from `q_idx/k_idx`, not from model-owned projections.
- Verified all recorded frozen blob identities, inspected the source/test/debug/evidence layout, and confirmed root pytest isolation.
- Re-read the session plan before deciding the transition/checkpoint proposal.
- No Python implementation, course-state edit, branch switch, test execution, commit, or push was performed.

### Error log

| Error | Attempt | Resolution |
|---|---:|---|
| Existing tracked planning history was replaced during initialization | 1 | Restored HEAD content and appended this session record; no course/source/freeze file was affected |

### Files modified

- `task_plan.md` — append-only session plan after restoring history.
- `findings.md` — append-only review findings after restoring history.
- `progress.md` — append-only session progress after restoring history.

### Observed checks

| Check | Result |
|---|---|
| Actual branch vs `CURRENT_STATE.md` | exact match: `learn/phase2` |
| Remote tracking | HEAD synchronized with `origin/learn/phase2` |
| Frozen source/evidence blob identities | all checked hashes match the freeze records |
| Planned C01 source | absent, as required before activation/scaffold |
| Planning diff whitespace | `git diff --check` passed |
| Tests | intentionally not run; prepared C01 files are not runnable before scaffold and no source changed |

---

## Session: 2026-09-06 — P2-C01 activation and C01-A scaffold

### Activation/scaffold execution

- **Status:** complete
- Re-read the planning workflow and persistent handoff.
- Reconfirmed branch `learn/phase2`, exact HEAD `f80c3f81db0fd0ff98b63eb131c3900fa4501f7f`, and prepared C01 state before branch-specific edits.
- Current pre-existing modifications are limited to the three persistent planning files from the completed readiness review.
- Atomically synchronized the four authorized state surfaces to `P2-C01 / C01-A active`; C02+ remains cold.
- Created the C01-A learner scaffold with task-card input validation and an explicit token-score TODO; no score, causal mask, or BlockMax implementation was added.
- Syntax compilation passed. The combined status command reported exit 1 only because its final negative search correctly found no stale inactive labels in the four activated documents.
- One final diff-inspection tool invocation had a JavaScript typo; it executed no command and changed no files.
- Confirmed the four status diffs are limited to activation/C01-A wording and that the new source ends at the learner TODO.
- Verified `py_compile`, a bounded contract/TODO smoke, forbidden-implementation absence, `git diff --check`, and unchanged frozen Phase 1 identities.
- The first smoke yielded during PyTorch loading without printing its session identifier; the process subsequently exited, and a bounded retry completed successfully.
- No acceptance/debug suite was opened or run. No commit or push was performed.

---

## 会话：2026-09-06 — P2-C01 完成 review 与 C02 准备

### Review 开始

- **状态：** 进行中
- 重新确认 `learn/phase2` 与 `CURRENT_STATE.md` 一致；起始 HEAD 为 `f80c3f8`。
- 在不改动 learner-owned 实现的前提下完成源码检查。
- 确认最终 return 已存在，vectorized BlockMax 结构内部自洽。
- 下一步：focused 执行、acceptance/regression、持久化学习规则/API 笔记；全部
  green 后才收口 C01 并准备 C02。

### Focused 验证

- **状态：** 完成
- task card focused debugger：1/1 通过。
- 完整 P2-C01 debug 文件：3/3 通过。
- review 中没有修改 learner source。

### Acceptance 首轮

- **状态：** 阻塞于 public-contract 校验
- P2-C01 acceptance：11/14 通过。
- 3 个失败均来自 Codex 最初 scaffold 的校验细节，不是 learner 的 token score、
  causal mask 或 BlockMax 数学实现。
- 已按 learner 明确要求更新权威教学规则，并补充本章实际学到的 API 笔记。
- 未运行更宽回归，未关闭 C01，未准备 C02，未提交或推送。
- 修正过度约束后的第二轮 acceptance 为 15/16 通过；唯一失败是 dtype mismatch
  的测试期望与当前源码异常类型不一致，已按当前源码合同调整测试。

### C01 gate 验证

- **状态：** 完成
- 修正后的 P2-C01 acceptance：16/16 通过。
- `.venv/bin/python -m compileall -q src`：通过。
- 稳定根测试：14/14 通过。
- 下一步：同步 C01 complete / C02 prepared 状态，再审计冻结面和最终 diff。

### 状态收口与下一章准备

- **状态：** 完成
- 四个主要状态面已同步为 P2-C01 complete、P2-C02 design prepared/not active。
- 新增 P2-C02 输入/输出设计卡；未创建实现或测试。
- 下一步：冻结面审计、最终 diff review、重跑受文档/状态修订影响的必要检查，
  然后提交并推送。

### 冻结面审计

- **状态：** 完成
- Phase 1 correctness 4 个 blob SHA 全部与 freeze record 一致。
- C05 benchmark/facts/profiler 4 个 blob SHA 全部与 freeze record 一致。
- `PATCH_GATE_P1_TO_P2-C01.md` 未修改。
- 完成 C01 Reference 的机械清理与最终中文语义注释，没有改变计算逻辑。

### 最终验证

- **状态：** 完成
- P2-C01 acceptance：16/16 通过。
- P2-C01 debug：3/3 通过。
- stable regression：14/14 通过。
- `compileall -q src`：通过。
- 独立循环 Oracle：35 组 `N/block_size` 组合全部通过。
- 下一步：按已授权流程提交并推送 `learn/phase2`。

---

## 会话：2026-09-07 — P2-C02 gate

### Gate 准备

- **状态：** 进行中
- learner 已完成 C02-A/B/C；Codex 按明确授权补齐 minimal validation、同步过期
  scaffold 注释和语义变量名，没有修改 C01 或 Phase 1 frozen source。
- `py_compile`、`compileall -q src`、手算 selection 样例与 stable 根测试 14/14
  已通过。
- 当前缺口：尚无 C02 专项 acceptance/debug evidence；下一步建立独立测试并运行。
- 已新增并运行 C02 debug 3 项、acceptance 11 项，首次全部通过。
- geometry matrix 扩展后 C02 acceptance 为 19/19；C01 debug 3/3、C01
  acceptance 16/16、根回归 14/14、compileall 和冻结面审计全部通过。
- Gate evidence 已满足；状态同步等待 learner 确认，不自动激活 C03。
- 最终复核修正 group debug 的观察内容；重跑 C02 debug+acceptance 22/22、
  compileall 与 diff whitespace 检查均通过。
- learner 已确认 P2-C02 gate 并授权 commit/push；完成状态已同步，未激活 C03。

### 当前测试结果

| 检查 | 结果 | 状态 |
|---|---|---|
| `py_compile selection.py` | exit 0 | pass |
| 手算 early/local/tie/canonical 样例 | 输出符合预期 | pass |
| `compileall -q src` | exit 0 | pass |
| 根 pytest | 14/14 passed | pass |
| C02 debug | 3/3 passed | pass |
| C02 acceptance | 11/11 passed | pass |
| C02 acceptance（扩展后） | 19/19 passed | pass |
| C01 debug | 3/3 passed | pass |
| C01 acceptance | 16/16 passed | pass |
| frozen source/evidence audit | 与 HEAD 一致 | pass |

---

## 会话：2026-09-09 — Foundation F0（模型链路阅读）

### 已确认

- learner 已从 `input_ids [B,T]` 推到 token/position embedding 的相加，并正确解释
  position tensor 增加 singleton batch axis 是为了广播。
- 已进入 `TransformerBlock` 的结构阅读；当前聚焦 Attention 子层与 FFN 子层的
  层级、residual 和 norm placement，尚未开始 F1 backend 重建。
- 已核对 MiniMax M3 的公开模型配置与推理实现：M3 使用 Gemma-style RMSNorm，
  结构上为 pre-norm。此结论用于心智模型，不改变本地 seed 源码。

### 下一步

- 让 learner 从 block 数据流中明确：哪一个操作跨 token 位置通信、哪一个仅在
  单 token 的 channel 轴上计算；然后继续 F0 的 attention 输入边界。

---

## 会话：2026-09-10 — Foundation F1（learner dense GQA candidate）

### 已确认

- learner 已以无 Python head loop 的 `[Hkv,G]` group-layout 实现 QK、causal
  mask、LSE、softmax 和 PV；QK/PV 均通过最小 runtime shape 执行。
- candidate 内部 output 已从 `[B,Hkv,G,T,D]` 正确恢复到
  `[B,T,Hq,D]`，使用 `permute -> flatten` 明确表达 `Hkv × G -> Hq`。
- 当前尚未完成：LSE 的同序恢复 `[B,Hkv,G,T] -> [B,T,Hq]`、
  `AttentionOutput` return、`causal=False` 分支及与 seed 的差分验证。

### 下一步

- learner 补齐 LSE shape restore 和条件化 `lse` return；随后运行第一次
  candidate/seed output、LSE 与梯度差分。

### F1 第一次 seed 差分（2026-09-10）

- learner candidate 的 causal valid mask 已按 `score[..., tq, tk]` 的 axis ownership
  修正为行 query、列 key、`tq >= tk` 时保留 score。
- 固定随机输入 `B=2, T=4, Hq=4, Hkv=2, D=3` 与 `DenseSDPABackend` 差分：
  - `causal=True`：output 最大差 `2.38e-7`，LSE 最大差 `0`；
    `dQ/dK/dV` 最大差分别为 `4.77e-7 / 7.15e-7 / 4.77e-7`。
  - `causal=False`：output 最大差 `1.79e-7`，LSE 最大差 `0`；
    `dQ/dK/dV` 最大差均不超过 `4.77e-7`。
- 该证据表明 learner 的 group-layout batched matmul、causal/non-causal 分支、
  O/LSE layout 和 PyTorch autograd 与 frozen dense seed 在 float32 舍入误差内等价。
- F1 candidate API 已补齐 `return_aux`：当请求该字段时，返回与现有 dense backend
  一致的机械 `backend_code=0`；`return_lse=False` 时不计算/重排 LSE，且返回
  `lse=None`。API 收口后的 causal/non-causal O/LSE 差分仍分别不超过
  `1.49e-7` / `0`，并通过 `py_compile` 与 diff whitespace 检查。
