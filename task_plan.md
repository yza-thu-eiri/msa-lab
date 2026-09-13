# Task Plan: MSA Lab persistent repository work

## 当前会话 — 2026-09-13 C03 深度复盘、production shadow 与 C04 准备

### 目标

在不重新打开已通过的 C03 runtime、不提前实现 C04 的前提下，把本章从“代码和测试
通过”提升为可复用的系统设计知识：复盘 learner 的设计过程，对照更成熟的模块/API
组织方式，建立 transparent Reference 到 production MSA execution 的分层地图，完善
C03 收尾教材，并为下一次 C04 激活准备清晰入口。

### 阶段

- [complete] A. 复核 C03 learner code、dense/advanced shell、课程合同与现有证据。
- [complete] B. 整理 C03 从顶层职责到 tensor/operator 的完整学习回顾。
- [complete] C. 对照 learner implementation 与更成熟的配置、模块、backend、aux 结构。
- [complete] D. 基于论文/官方实现与仓库生产路线建立 Reference -> production MSA 地图。
- [complete] E. 创建/完善 C03 收尾文档，并窄更新 routing、findings、progress。
- [complete] F. 准备 C04 chapter 入口、前置问题和学习顺序，但保持 not active。
- [complete] G. 验证链接、状态、文档格式、C03 tests、编译与 frozen-source 边界。

### 边界

- 不修改 learner-owned `src/msa_lab/model/msa_attention.py` 或 frozen References。
- production 内容用于 execution awareness，不在本轮预设 Triton/kernel API 或性能结论。
- C04 只准备“问题、输入输出、学习顺序和激活条件”，不展开实现答案或 acceptance。
- learner 已在收尾完成后明确授权 commit/push 全部工作区改动；仍不激活 P2-C04。

### Errors encountered

| Error | Attempt | Resolution |
|---|---|---|
| 读取 `src/msa_lab/model/attention.py` 与 `block.py` 失败 | 按常见模块拆分猜测 seed path | 确认 seed 将 attention、FFN、Block、TinyLM 合并在 `src/msa_lab/model/tiny_lm.py`；后续按真实 symbol 读取，不再假设文件布局 |
| arXiv export API 返回 HTTP 429 | 直接读取 `2606.13392` API 摘要 | 不重复请求；production 事实改用官方 `MiniMax-AI/MSA` README/CuTe-DSL README 与仓库固定 paper snapshot，文档明确来源边界 |
| 最终状态补丁未命中 E 阶段文本 | 预期 E 仍为 `in_progress` | 重新读取计划后确认 E 已是 `complete`，只更新实际仍在进行的 G 阶段 |
| 并行 pytest 在 30 秒窗口只返回进度、未返回 exit code | 同时运行 Phase 1、Phase 2、stable 三组 | 确认无残留进程后顺序复跑；Phase 1+2 `106/106`、stable `14/14` 均以 exit 0 完成 |
| staged diff check 报 learner Python 行尾空格 | 新增文件暂存后检查才覆盖此前 untracked 内容 | 不擅自格式化 learner-owned 源码；保留原样提交，单独确认 Codex-authored 文档/测试 surfaces 无 whitespace error |

## 当前会话 — 2026-09-13 P2-C03 完成与 Forward-half 收口

### 目标

在保持 TinyLM/TransformerBlock 外部合同和 frozen C01/C02/Phase 1 Main 不变的前提下，
由 learner 边写 `CausalMSAAttention` 边完成 constructor、forward、selection injection
与 aux 边界推导。

### 完成状态

- [x] learner 明确确认恢复并激活 P2-C03。
- [x] 新建 learner-owned 空 class，不预填核心实现或完整接口答案。
- [x] learner 完成 constructor、forward public contract 与 Main/Index 参数 ownership。
- [x] 接通 fixed-selection control、真实 C01+C02、frozen Main、O/LSE、`o_proj` 与 aux。
- [x] 完成 real-to-fixed replay、all-visible-to-dense、复杂度账本与上游回归。
- [x] 明确标记 `FORWARD HALF CLOSED`；P2-C04 prepared 但不自动激活。

### 边界

- `src/msa_lab/model/msa_attention.py` 为 learner-owned；未经明确授权不补写核心代码。
- 当前不接入 TinyLM，不进入 C04/KL、训练状态或 kernel。
- C03 debug tests 为 Codex-assisted regression；核心 attention implementation 由 learner
  亲自完成并能解释数据流、shape、分支汇合和证据边界。

## 当前会话 — 2026-09-12 Foundation 学习收口

### 目标

关闭 dense core 学习插曲，保留 learner candidate 与源码对照材料作为学习证据，但不把
active runtime 替换设为回到 P2-C03 的前置条件。同步当前状态、未来定点重开条件和
scratch 定位，避免 Foundation 内容继续干扰主线。

### 阶段

- [x] 复核当前状态、所有权合同、Foundation task、源码阅读指南与 scratch 内容。
- [x] 将六课标记 complete，并写明学习完成不等于 active runtime promotion。
- [x] 同步 `CURRENT_STATE` / routing，使 P2-C03 可在 learner 下次确认后恢复顶层设计。
- [x] 收敛 scratch 与未来重开地图，不修改 runtime、candidate 核心或 frozen Reference。
- [x] 验证文档链接、状态一致性、runtime 零 diff 与 `git diff --check`。

### 决定

- dense seed 继续作为当前可运行 baseline；candidate 是 learner-owned 透明学习实现。
- 不因本轮学习自动处理 state-dict migration、rectangular causal、低精度 LSE 或性能优化。
- 下一次主线动作是恢复 P2-C03 顶层设计，不自动激活或创建 C03 source/tests。
- 只在具体消费者出现时定点重开：C03 看 attention/backend 边界，C05 看状态路径，
  P3 看 SDPA/显式中间量与 GPU execution。

### 本轮工具错误

| 错误 | 原因 | 处理 |
|---|---|---|
| 两次 `apply_patch` 未命中 | 目标行已在前一教学轮更新，且一次草稿包含错误占位文本 | 重新读取窄上下文后用精确行完成更新；未产生错误文件或 runtime 修改 |

## 当前会话 — 2026-09-12 Dense Core 源码对照课程

### 目标

将 seed/candidate 的逐行比较固化为可跨会话恢复的中文课程，从外层调用进入
`TinyCausalLM -> TransformerBlock -> CausalGQAAttention -> backend -> FFN`，解释
高级结构的调用链、API/状态边界与真实逻辑差异；C03 和后续工程领域保持 cold。

### 阶段

- [x] 核对 Foundation 课程边界、seed/candidate 源码和外层真实消费者。
- [x] 建立主源码阅读指南与分类差异账本。
- [x] 将阅读入口接入 Foundation 任务卡，保持 `CURRENT_STATE.md` 不变。
- [x] 按“一次一个完整 class”完成六轮源码阅读与 learner 复述。
- [x] 完成返回链复盘；active promotion 明确延后到真实需求和 learner 再次确认。

### 决定

- 阅读顺序为外到内；外层只读训练/生成/checkpoint 中约束 model API 的必要行。
- 完全相同的逻辑跳过，等价写法简述，API/LOGIC/STATE/EXECUTION 差异展开。
- checkpoint/resume、C03 routing 和 production kernel 只标记 deferred。
- 本轮文档落地不修改 active runtime、learner candidate、frozen Reference 或课程状态。

---

## 当前会话 — 2026-09-09 Foundation Interlude 启动

### 目标

将 dense seed 从黑盒转为只读 Oracle，并在不替 learner 编写核心 runtime 的前提下，
建立 dense GQA backend、attention module、TransformerBlock 与 TinyCausalLM 的
learner-owned 重建路线；C03 继续保持未激活。

### 阶段

- [x] 审计 seed 与 learner-owned source 的 Git 历史、模块范围与课程边界。
- [x] 与 learner 确认最终核心 runtime 归属、C03 前置时机、Oracle 策略与测试归属。
- [x] 建立代码所有权合同和 Foundation Interlude task card，并同步当前课程状态。
- [ ] 与 learner 从 `input_ids -> loss` 完成 F0 全链路阅读与 shape ledger。
- [ ] 依次完成 F1 dense backend、F2 attention、F3 block/LM 的 learner implementation
  与 evidence gates。

### 当前边界

- 不创建或代写 Foundation Interlude 的 Python 核心实现；learner 的首个实现尝试先行。
- frozen P1 与完成的 P2-C01/C02 继续只读。
- C03/C04+、trainer rewrite 和 kernels 保持 cold。

---

## 已被 Foundation Interlude 取代的会话 — 2026-09-08 P2-C03 顶层设计启动

### 目标

在不读取 C03 acceptance assertions、不修改 learner-owned 源码的前提下，确认
Phase 2 当前状态，并与 learner 先完成 one-layer MSA forward 的顶层职责、输入、
输出、不变量、下游消费者和语义中间量分解；双方确认后再决定章节激活与完整
scaffold。

### 阶段

- [x] 确认实际分支与 `CURRENT_STATE.md` 一致，C01/C02 已完成且 C03 尚未激活。
- [x] 读取规定的上层课程上下文与 Phase 2/C03 概览，不进入详细验收断言。
- [x] 建立 C03 在 `X -> Index -> Selection -> Main -> O/LSE` 中的顶层问题地图。
- [ ] 通过 learner 参与共同确定 semantic intermediates，而不是预先给出实现布局。
- [ ] 双方确认分解后，再同步激活状态并建立完整、内聚、但不代写核心计算的 scaffold。

### 当前边界

- learner 的“开始做 C03 学习”视为章节启动确认；章节状态同步与 learner 源码
  授权仍分开，当前尚未获授权修改 learner-owned 源码。
- 不提前进入 C04 KL/ownership、C05 training state 或 production kernel。
- 不读取详细 acceptance assertions。


## Goal

维护可跨 Codex 会话恢复的仓库计划、发现和进度记录；当前目标是在
`learn/phase2` 上为 learner 已完成的 P2-C02 selection Reference 建立专项
evidence、完成 gate 验证，并在全部证据通过后同步课程状态。

## Current Phase

Foundation dense learning complete — P2-C03 top-level design prepared, not active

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
| Foundation Interlude read-order patch did not match the current wording | 1 | No partial write; inspected exact sections and will apply a narrower patch |

---

## 当前会话 — 2026-09-07 P2-C02 gate

### 目标

为 learner 已完成的 `selection.py` 建立独立的边界/不变量 evidence，运行专项
acceptance、上游回归与 compile 检查；只有全部通过后才关闭 P2-C02。

### 阶段

- [x] 确认 C02 learner implementation、minimal validation 与已有回归状态。
- [x] 检查现有 Phase 2 test 风格和 Phase 1 consumer contract。
- [x] 创建不转录实现的 C02 debug/acceptance evidence。
- [x] 运行专项 evidence、上游回归、compileall 和冻结面审计。
- [x] 按 learner 明确确认同步 C02 completion 状态；不激活 C03。
- **状态：** gate 与状态同步完成；正在执行已授权的 commit/push

### 决定

- 不读取不存在的隐藏 C02 assertions；基于 task card 的公开不变量建立独立 Oracle。
- 若测试发现 learner selection 逻辑问题，先报告最靠前 blocker，不自动改写算法。
- learner 已明确授权 commit/push；继续不修改 frozen C01/Phase 1 Reference。

### 专项 evidence

- C02 debug：3/3 通过。
- C02 acceptance：11/11 通过。
- acceptance 使用独立逐 row Oracle，并验证 Phase 1 support round-trip。
- 扩展 geometry matrix 后 C02 acceptance：19/19 通过。
- C01 debug 3/3、C01 acceptance 16/16、stable regression 14/14、compileall
  全部通过；冻结 source/evidence 与 HEAD 一致。

### 遇到的错误

| 错误 | 尝试 | 处理 |
|---|---:|---|
| 新增的 group debug 最初使用 `k=1`，名称声称观察独立 non-local ranking，但实际只能观察 forced local | 1 | 改为三 block、`k=2`，让两个 Hkv group 分别选择不同 non-local block；C02 debug+acceptance 22/22 通过 |

---

## Current session — 2026-09-06 P2-C01 activation-readiness review

### Goal

Read the routed freeze/Phase 2/C01 materials and propose the exact activation transition and learner-first checkpoints without implementing Python, switching branches, committing, or pushing.

### Phases

- [x] Verify actual branch and starting worktree; read AGENTS/state/routing/profile/coaching/transition context.
- [x] Read Phase 1 C04/C05 freeze, compact handoff, and frozen GPU facts.
- [x] Read only the Phase 2 overview/C01 section and the C01 task card; keep detailed test assertions and future chapters cold.
- [x] Inspect repository layout and freeze identities; synthesize the transition/checkpoint report.
- [x] Stop for learner confirmation before any activation edit or C01 source scaffold.

### Decisions

- Preserve the existing cumulative `learn/phase2` branch policy.
- Treat chapter activation metadata and authorization to implement learner source as separate boundaries.
- Follow the prepared C01 mathematical Reference boundary (`Qidx/Kidx -> Midx`) unless the learner explicitly chooses the optional projection wrapper later.
- Do not inspect prepared test assertions before a meaningful learner attempt or an observed failure.

### Errors encountered

| Error | Attempt | Resolution |
|---|---:|---|
| Planning-file initialization replaced existing tracked history | 1 | Restore each file from HEAD and append this session instead of replacing prior records |

---

## Current session — 2026-09-06 P2-C01 activation and C01-A scaffold

### Goal

Atomically mark P2-C01/C01-A active across the four authorized state surfaces, then create only the learner-first token-score scaffold with public input validation and an unimplemented scoring TODO.

### Phases

- [x] Reconfirm branch `learn/phase2`, HEAD `f80c3f8`, and the declared prepared state.
- [x] Patch the four authorized status documents without touching the historical transition contract or stale READMEs.
- [x] Create `src/msa_lab/reference/index_blockmax.py` with C01-A contract validation plus TODO/`NotImplementedError` only.
- [x] Verify status consistency, syntax/import health, scope diff, and frozen Phase 1 identities without running acceptance.
- [x] Stop for the learner's token-score attempt; do not commit or push.

### Decisions

- Keep the public task-card function `causal_index_blockmax(q_idx, k_idx, *, block_size)`.
- Implement basic public input validation as authorized scaffold infrastructure.
- Leave the exact score expression to the learner; do not implement causal masking or BlockMax.
- Treat C02 and later chapters as cold in every updated status surface.

### Errors encountered

| Error | Attempt | Resolution |
|---|---:|---|
| Status-check command returned exit 1 after its negative stale-label search found no matches | 1 | Interpreted the positive status output separately; the no-match result is the desired state and no retry is needed |
| Final diff-inspection tool script contained a stray identifier | 1 | No command executed and no files changed; retry with the corrected tool call |

---

## 当前会话 — 2026-09-06 P2-C01 review、收口与 C02 准备

### 目标

在不修改 learner-owned 逻辑的前提下 review 已完成的 C01；若 focused、
acceptance 与 regression 检查全部通过，则记录新学到的 PyTorch API 和 learner
参与高层设计的规则，关闭 P2-C01，仅准备但不激活 P2-C02，最后提交并推送
`learn/phase2`。

### 阶段

- [x] 重新确认实际 branch、HEAD、worktree 与声明的 P2-C01 状态。
- [x] review 完成的源码并运行最窄的语义/debug 检查。
- [x] 运行 P2-C01 acceptance 及所需 upstream regression/compile 检查。
- [x] 更新 API 笔记与权威 coaching/profile 规则。
- [x] 关闭 P2-C01，并在不激活、不实现的前提下准备 P2-C02。
- [x] 审计 frozen Phase 1 surfaces、复查最终 diff，并准备已授权的提交与推送。

### 决定

- review 期间不修改 learner-owned `index_blockmax.py` 逻辑。
- C02 准备只表示 routing/task context ready；在 learner 明确激活前保持 cold。
- 新 chapter scaffold 必须从输入/输出合同与共同分解开始，让 learner 先参与高层
  设计，再提供多层代码 scaffold。

### 遇到的错误

| 错误 | 尝试 | 处理 |
|---|---:|---|
| C01 acceptance 有 3 个 public-contract 用例失败 | 1 | 数学结果 11 个用例通过；停止收口与推送，等待 learner 修正两类异常类型和一条报错关键词 |
| 修正 acceptance 过度约束后，dtype mismatch 的期望异常与当前源码不一致 | 2 | 保持当前源码的 `ValueError` 合同，并让测试按该合同验证 |
| 更新 planning 记录时使用了翻译前的英文匹配行，patch 未应用 | 1 | 读取文件尾部后，改用当前中文行重新应用；没有文件被部分修改 |
| First scaffold smoke yielded while PyTorch was loading and its session ID was not printed | 1 | Confirmed the process exited, then used a bounded explicit smoke that completed and passed |
