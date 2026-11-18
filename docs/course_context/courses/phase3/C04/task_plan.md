# P3-C04 · Execution Plan

## 2026-11-18 · 七阶段复盘与 Gate 收口审查

原定 S01–S05 学习和扩展技术复盘均已覆盖；原 TASK 六项 Gate 证据满足，2026-11-18 learner 明确确认收口，Gate PASS。本 planning workspace 冻结。唯一恢复入口：[HANDOFF / Gate Review](HANDOFF.md)；精炼复习：[C04 Learner Notes](../../../../learning/phase3/C04_LEARNER_NOTES.md)。下方历史调查计划仅保留工作轨迹，不再作为当前执行清单。不重跑采集、不开展额外消融、不修改 Kernel，不自动激活 C05。动态状态仍由 CURRENT_STATE.md 维护；后续知识与研究候选按 Handoff 指定消费者恢复。

## 2026-11-18 · 最终 Gate Review（当前唯一入口）

已完成全部七个技术复盘阶段、S04 原始证据复核、成功 SourceCounters 指令级归因及研究候选归档。当前 [HANDOFF.md](HANDOFF.md) 是最终验收入口；原 TASK 六项证据达到本章目标，等待 learner 确认收口。无需新增 GPU 实验、受控消融、完整 batch 采集或进一步优化；不启动 C05。延期项目及 R05b 因果可见机会归一化诊断见 handoff 和研究账本。下方各历史执行计划保留作追溯，不再作为待办任务。


## 2026-11-17 · S05 性能调查收敛与 Triton 学习候选（learner 复核）

> 研究候选独立账本：[MSA_RESEARCH_CANDIDATES.md](../../../../learning/MSA_RESEARCH_CANDIDATES.md)。恢复 7 月候选，归档本次二维 Packing/Local + Combine 与 CPU 路由复算及未完成精算；不扩张 S05 Gate，不提前读取官方实现进行设计对照。


**边界**：沿用 TASK.md 的 S05 / Chapter Gate 与 Stage C 原合同；本条不激活新章节、不新增 Gate、不授权修改 kernel 或运行 GPU。当前课题仍是 learner-led 的真实性能归因，而非生产级调优。

- [ ] 先收口当前 N8192/K8 Main 调查：成功的 SourceCounters run `manual_sync_source_20261115T121700Z`（commit `b92121a021a147ef526c9d65c482a13cc6213802`）已替代旧采集失败 blocker；结合现有 PC/SASS、PTX/TTGIR、9 个循环内 BAR 的源码归因及 3 个循环外 BAR，区分 H1 协作/同步结构与 H2 前序生产者延迟；保留 MIO/Short Scoreboard 竞争解释。PC 样本分布不是耗时占比。
- [ ] 由 learner 选择一项最小的、可区分竞争解释的证据或对照（必要时单一参数消融，另行授权）；明确预测、反证、correctness、可比计时和资源变化。不要为了减少 BAR 数量而扩展为全配置调参。若现有证据已足够完成原学习目标，记录未证事项并复盘 Gate；不强求优化成功。
- [ ] 后置学习候选（建议 C05 GQA 物理复用与 Sparse Main 深化时按实际任务纳入）：普通 Triton Tile/num_warps、编译 Layout 与 convert_layout、num_stages/循环流水线、寄存器/Shared Memory 与资源权衡、受控参数搜索。以实际 Sparse Main 小步 patch 和证据验证为主，不开平行课程，不预设完整学习矩阵。S05 仅补足下一项调查所需的最小知识。
- [ ] 深层优化作为条件性 backlog：独立 reduction scratch 分配、Warp 沿有效 Query 行划分、QK→PV Fragment 兼容、K/V 预取与 buffer 生命周期。优先尝试普通 Triton；只有其表达能力被实际证据证明受限时才考虑 Gluon、编译器修改或 CUDA。以上均非 S05 Gate 前置。
- [ ] 最终收口：审查六配置 Main/Dense/Joint 总账、原章节 Gate 六项和 S04 尚待归档的原始证据；learner 自述因果链与未证边界后才决定是否关闭 C04。动态状态仍由 CURRENT_STATE.md 单独维护，本条不改课程状态。

## 2026-11-14 · Stage B2 unattended batch collection integration

- [x] 在原始 `learn/phase3` checkout Fast-forward 到远端 `5dc8eda`；同步前后保留用户的 S04 staged evidence、`.vscode/settings.json` 和两个 backup。
- [ ] 核对 Runner 与 Capture plan、Driver、Validator、NCU/NSYS 导出接口，补足 batch 层 CPU-only failure/resume/index regression。
- [ ] 执行 CPU-only preflight、plan、语法和窄测试，选择性提交 Runner、测试与本章准备记录。
- [ ] 回读远端后，按 learner 的一次性授权启动完整 67-action B2 batch；每五项 archive/push，失败立即停止保留现场。

## 2026-11-14 · Stage B2 G2 Main N8192/K8 NCU Evidence Review

**目标**：只读审查 learner 已运行的第一项固定 G2 task，确认执行身份、原生/派生报告、八个 Section、实际 Replay Pass、Kernel 身份、关键指标非空与安全边界；不重跑 GPU/NCU，不替 learner 完成性能归因，不自动启动其余 G2/G3。

### Phase 状态

1. **Local/Git、课程合同与用户现场快照：complete**
   - 原始 Local checkout、`learn/phase3`、本地/远端基点均为 `e16d959c1e47948dfb22ce9971ab9fc3ea31d767`。
   - 两组 staged S04、`.vscode/settings.json` 与两个 backup 已冻结 33 个路径的 SHA-256、index entries 与状态集合。
2. **Run 完整性、执行基点、source identity 与 validator 审查：complete**
3. **NCU 原生报告、八 Section、17 Replay Pass、Kernel/关键指标回读：complete**
4. **Review 文档、白名单提交、Push 与远端/用户现场回读：complete**
   - 提交前 fetch 确认 `origin/learn/phase3` 仍为执行基点 `e16d959c1e47948dfb22ce9971ab9fc3ea31d767`；白名单外用户文件 SHA-256、index entries 与状态集合保持不变。

### 审查边界

- 只归档第一项 `main-n8192-k8`，不把它写成全部 G2 完成。
- NCU replay duration 不与 Hot Graph Event latency 直接比较；报告完整不等于瓶颈归因完成。
- 机器 validator 的后两层保持原始 `NOT_VERIFIED`；人工回读结论独立写入 Review，不改写 raw evidence。

### Errors Encountered

| Error | Attempt | Resolution |
|---|---:|---|
| 首次只读指标抽查猜测了不存在的 CSV 列 `dram__bytes.sum` | 1 | 脚本只读失败、无文件变化；先枚举本机 NCU 2025.1.1 的真实 663 列，再使用 `dram__bytes.sum.per_second` 等实际字段及其单位 |
| 一度误以为 validator CLI 会覆盖 raw validation | 1 | 立即检查 CLI；本次未传 `--output`，只打印 stdout，原文件仍为 2940 bytes / SHA `e4f779…f54d`，现场未变化 |
| 首次组合 planning patch 使用了错误的 `progress.md` 标题 | 1 | patch 整体拒绝、无部分修改；读取真实标题后拆分为精确 patch |
| `git diff --check` 报告 NCU 原生 `details.txt` 的表格对齐行尾空格 | 1 | 不清洗、不改写已纳入 validator SHA 的 raw profiler 输出；对该精确路径以外的代码/文档/manifest 执行 diff check 并记录原始文件例外 |

## 2026-11-14 · Stage B2 G2 CPU-only Preparation

**目标**：在已通过独立复审的 G1 基础上，只准备 G2 定向采集工程与可审计命令。修复 Timing 历史 Summary 合同，锁定本机 NCU Section Profile，建立高开销顺序/失败停止/报告大小/Replay Pass/日志合同，增加 NSYS SQLite 派生摘要，并生成六个代表性 plan。不得运行 GPU、Triton JIT、NCU、NSYS 或 Benchmark，不修改 learner-owned Kernel、Frozen Reference、历史 raw evidence 或 `CURRENT_STATE.md`。

### Phase 状态

1. **Local/Git、课程合同与用户现场快照：complete**
   - 原始 Local checkout、`learn/phase3`、本地/远端 HEAD 均为 `73bd24171a6001f3ce094fda152d73b4b8284a4e`。
   - 两组 staged S04、`.vscode/settings.json` 和两个 backup 已冻结 SHA-256、index entries 与逐路径状态。
2. **Timing 历史 Suite Summary 与现有 validator 合同审计：complete**
3. **本机 NCU section inventory 与 G2 Section Profile 设计：complete**
4. **高开销顺序执行、fail-stop、size/pass/log 安全合同：complete**
5. **NSYS SQLite → CSV/JSON 只读摘要与验证：complete**
6. **六配置 G2 plan/命令、CPU-only tests 与 dry-run：complete**
   - 26 项 unittest、`py_compile`、`bash -n`、JSON 解析和 `git diff --check` 通过；G0 preflight 只读观察本机 24 个 section，生成 61 个 enabled plans 与六个 G2 plan，`gpu_actions_executed=0`。
   - G1 真实 NSYS SQLite 在临时目录完成只读派生导出，源文件 SHA-256 与 mtime 未变化。
7. **白名单提交、Push、远端与用户现场回读：complete**
   - 提交前 fetch 确认 `origin/learn/phase3` 仍为基点 `73bd24171a6001f3ce094fda152d73b4b8284a4e`；白名单外用户文件的 SHA-256、index entries 与逐路径状态集合保持不变。

### 固定边界

- `ncu --list-sections` 只读取本机 CLI section 清单，不附着或启动目标程序；任何 section 名必须以该输出为证据，不能猜测。
- G2 每次只允许一个独立任务；任何 target/validator/readback 失败立即停止，不自动进入下一项，不静默删减 section、指标、replay 或替换 Kernel。
- NSYS 派生 CSV/JSON 只增加可审计索引，原生 `.nsys-rep` 与 SQLite 必须保留；CPU-only mock 只能证明 schema/导出逻辑，真实字段留待正式 G2 回读。
- 本轮仅生成命令，不执行。G2/G3、课程状态和性能归因仍需后续单独授权与 learner 分析。

### 停止条件

- 任一测试意外 import/执行 torch、triton、CUDA binding 或 profiler target；
- 六个 plan 无法锁定 workload、target identity、output root 或 profiler 参数；
- section 不存在于本机 inventory，或报告大小/Replay Pass/日志合同不能 fail-closed；
- 白名单外路径变化，用户现场 SHA/index/status 不一致，或 Push 前远端基点移动。

### Errors Encountered

| Error | Attempt | Resolution |
|---|---:|---|
| 首次组合 patch 对 `metrics_manifest.json` 使用了不匹配的上下文 | 1 | patch 整体拒绝、无部分修改；读取实际行后拆分为 matrix/inventory 与 metrics 两个精确 patch |

## 2026-11-14 · Stage B2 G1 GPU Smoke 原始证据审查与归档

**目标**：只读审查 learner 已执行的固定 N1024/K8 Main Compile → NCU basic → NSYS smoke；不重复运行 GPU/JIT/Profiler/Benchmark，不修改 raw evidence、learner-owned Kernel、Frozen Reference 或 `CURRENT_STATE.md`。审查通过后，仅选择性归档三组证据与本章审查文档。

### Phase 状态

1. **Local/Git 与用户现场快照：complete**
   - 原始 Local checkout、`learn/phase3`、本地/远端基点均为 `a458dea1737aebcf135bea6eedc707814e9dbefb`。
   - 两组 staged S04、`.vscode/settings.json` 和两个 backup 已建立 SHA-256/index/status 快照。
2. **三组 raw evidence 完整性与固定合同审查：complete**
   - Compile、NCU、NSYS 子进程均 exit 0；validator 重放均 PASS；三组 correctness、metadata、input tensor 与 source SHA 身份一致。
3. **Profiler 报告四层回读：complete**
   - 三模式均 `file_exists=PASS`、`report_readable=PASS`；经 TTIR/PTX/metadata、NCU CSV/details 与 NSYS SQLite 定向回读，目标 Kernel/Graph 身份和 G1 范围内关键指标均已人工核验。
4. **审查记录与白名单归档准备：complete**

### 审查边界

- G1 只证明固定小规模对象可编译、Profiler 报告可读、目标身份可辨认、基础资源/时间线字段可回读；不等于稳定 Benchmark、完整瓶颈归因或 Stage C/C04 Gate 通过。
- NCU duration 是 profiler replay 下的测量，不替代既有 GPU Event Benchmark；NSYS 使用 software-instrumented node trace，不能据此推断低开销 production timeline。
- Optional NCU Joint Graph、Cache Control、Source/SASS 仍为 `NOT_READY`，不因本轮 smoke 自动放行。

### Errors Encountered

| Error | Attempt | Resolution |
|---|---:|---|
| 首次只读 source-SHA 审计脚本缺少右括号，Python 解析失败 | 1 | 未写入任何文件；修正后重跑，6/6 source SHA 与当前 checkout 一致 |

## 2026-11-14 · Stage B2 G0 Preflight 定向修复

**目标**：修复网页独立审查指出的采集成功语义、失败传播与 G1/Optional 计划边界；仅运行 CPU-only static/mock evidence。不得启动 GPU、Triton JIT、NCU、NSYS、CUDA Graph Replay 或正式 Benchmark，不修改 learner-owned Kernel、Frozen Reference、历史 raw evidence、`CURRENT_STATE.md`。

### Phase 状态

1. **Local/Git 与用户现场快照：complete**
   - 原始 Local checkout、`learn/phase3`、本地/远端 HEAD 均为 `b96abb822766c9bf9ba46639d6eda2683322256e`。
   - 已冻结两组 staged S04、`.vscode/settings.json` 与两个 backup 的 SHA-256、Git index entries 和逐路径状态。
2. **失败语义与报告合同审计：complete**
   - 已确认非零退出码可被旧 validator 错标 PASS；Driver 未把 validation FAIL 转为非零退出；compile index 空列表可被文件存在检查误收。
   - 已确认 G1 shell 允许附加参数；`cuda.bindings` 在 compile 路径无条件导入；4 个 optional NCU variant 未实现专属命令语义。
3. **Fail-closed validator/driver 与四层验收实现：complete**
4. **G1 固定对象/参数与 Optional NOT_READY 实现：complete**
5. **CPU-only mock/static/preflight 验证：complete**
6. **白名单提交、Push 与远端/用户现场回读：complete**

### 本轮验收边界

- 采集 `PASS` 必须同时满足子进程 exit 0、必需现场完整、目标产物非空且满足当前可离线检查的模式合同；失败现场完整只由独立 `evidence_preserved=true` 表达。
- G1 报告验收分为 `file_exists`、`report_readable`、`target_identity_verified`、`key_metrics_verified`；G0 无真实报告时后两层保持 `NOT_VERIFIED`。
- G1 shell 固定 N1024/K8 Main、compile→NCU basic→NSYS、固定 profiler range/trace 参数，拒绝附加参数；任一步 validation FAIL 必须阻止下一模式。
- Joint Graph、Cache Control、Source/SASS optional NCU variant 在专属命令与验证尚未实现前统一 `NOT_READY`，不得生成可执行命令或计入 enabled plans。

### 停止条件

- 任一 CPU 测试意外 import/执行 torch、triton、CUDA binding 或 profiler target；
- 白名单外路径发生变化，或用户现场 SHA/index/status 不一致；
- 远端在提交前离开本轮基点，或 Push 非 fast-forward；
- 无法以 mock evidence 证明 validation FAIL 会沿 Driver/Shell 传播为非零退出。

### Errors Encountered

| Error | Attempt | Resolution |
|---|---:|---|
| 同一 `apply_patch` 同时 delete/add validator 被工具拒绝 | 1 | 无部分修改；改成两个独立 patch 后立即 `py_compile` |
| 初次 guard 观察到 Python 启动时已有空 `cuda` namespace | 1 | 不把 namespace 误判为 binding；改为精确检查 `cuda.bindings`/`cuda.bindings.runtime`，并用 import blocker 验证 compile 路径 |

## 2026-11-14 · S05 Stage B2 Profiling Capture Preflight（本轮工程任务）

**目标状态只能是 `READY_FOR_GPU_SMOKE` 或 `BLOCKED`。** 本轮只完成 G0 Static / Mock Preflight：准备独立 profiling driver、Timing/NCU/NSYS 矩阵、工具兼容性记录、指标与原始归档合同，并运行不会创建 CUDA Context 的静态/CPU-only/mock 测试。禁止 GPU Benchmark、NCU/NSYS 实际采集、Triton JIT、CUDA Graph Replay；不修改 learner-owned Index/Selection/Main Kernel、Frozen Reference、历史 raw evidence 或 `CURRENT_STATE.md`，不提交/推送。

本轮是 learner 单独授权的采集工程准备，不改变课程真源中“Stage C ready_not_active、理论模型 learner review pending”的状态；preflight 就绪不等于 Stage C 激活、性能归因完成或 C04 Gate 通过。

### Phase 状态

1. **Local checkout 安全同步：complete**
   - 原 checkout/`learn/phase3` 保持不变；`e4c5f62` 经路径交集检查后 fast-forward 到 `0ea1610`。
   - `.vscode`、两组 staged S04 raw run、两个 untracked backup 的路径集合、SHA-256 与 index entries 同步前后完全一致。
2. **课程/Profiler 合同恢复：complete**
   - 已读 `AGENTS.md`、`CURRENT_STATE.md`、`COACHING_PROTOCOL.md`、CUDA investigation playbook、C04 TASK/Start Card/Stage B-C Audit/Theory 与 C03 profiler findings。
3. **现有 Harness 与 Kernel 调用链审计：complete**
   - 核对 `make_state`、五类 launch、producer/target、Graph node、Dense backend 与自动 Git 隔离边界。
4. **G0 工程实现：complete**
   - 新建 `runs/p3_c04_s05_performance/b2_capture/`，提供 matrix/manifests、plan-only driver、preflight、capture shell、validator、README/tests。
5. **CPU-only/mock 验证与历史 timing 只读兼容检查：complete**
6. **Preparation Report 与 G1 唯一命令：complete**

**G0结论：`READY_FOR_GPU_SMOKE`。** 这不是GPU能力PASS；G1仍需learner下一轮明确运行命令并先Review原始报告。

### 本轮停止条件

- 任一检查会 import torch/triton 并可能初始化 CUDA；
- 新工具路径与现有 learner-owned Kernel 发生语义耦合或需要改写 Kernel；
- profiler 参数无法由本地 CLI 元数据/帮助证明，且未能保守标为 `NOT_VERIFIED`；
- 新文件覆盖既有路径、历史 raw run 或用户本地修改；
- CPU-only 测试无法证明 plan-only 与实际执行入口 fail-closed 隔离。

### Errors Encountered

| Error | Attempt | Resolution |
|---|---:|---|
| 初始 checkout 比远端落后 12 commits 且有用户改动 | 1 | learner 授权受约束 fast-forward；路径交集为空，`merge --ff-only` 成功并以 SHA/index 快照复核 |
| 首次 planning patch 假定了错误的 `findings.md` 标题 | 1 | patch 整体拒绝、无部分修改；读取真实标题后用精确上下文重试 |

## 2026-11-13 · 当前执行位置（覆盖下方历史动作）

**Stage B 的 N1024/4096/8192 × Ksel8/32 六配置、五对象独立 CUDA 进程探索性 Hot GPU Benchmark 已全部执行、Review和归档。** 最新 [S05_B8_N8192_K32_BENCHMARK_REVIEW.md](S05_B8_N8192_K32_BENCHMARK_REVIEW.md) 含六配置完整结果；[CURRENT_STATE.md](../../../CURRENT_STATE.md) 是动态进度唯一真源；当前继续入口 [S05_ISOLATED_START_CARD.md](S05_ISOLATED_START_CARD.md)。

**当前下一步：Stage C ready_not_active，先完成 Dense / Sparse Main / Joint 理论算量推导与实测对照**，讨论与选择一个最重要的因果机制，再准备少量TTGIR/PTX/register/shared/CTA/必要NCU证据，最后由learner做归因并复盘Chapter Gate。**不再跑 Stage B 全矩阵，不默认跨运行重复，不自动优化learner-owned Kernels；S05/C04 Gate未关闭。**

**Git与执行边界：** 自动一键Harness已真实通过多轮GPU执行并正确归档；如网络SSH在已完成GPU实验后的第4/5步断开，保留当次唯一run目录手动归档，不能为了Push重复执行GPU。历史本地S04 staged raw-run及`.vscode`修改不得隐式提交。

---


**动态状态唯一真源**：`docs/course_context/CURRENT_STATE.md`；章节范围与 Gate 见 [TASK](TASK.md)。S01/S02 已完成设计学习；S03 learner-owned Sparse Main 固定支持集正确性已经归档，`n34`/`n256` O/LSE 均 PASS。S04 Case E/F 的 A4000 GPU stdout 正确性已 Review 通过（见 progress）；S04 新增 raw-run 目录和退出码/源码快照仍待核验。Learner 已允许进入 S05 Stage A **设计与 Codex 脚手架准备**，S05 GPU Benchmark 尚未启动、C04 Chapter Gate 尚未通过。S03 的历史执行合同见 [S03_CODEX_HANDOFF.md](S03_CODEX_HANDOFF.md)，学习问题与复习题见 [S03 Error Review](../../../../learning/phase3/C04_S03_LEARNER_ERROR_REVIEW.md)。


## 2026-11-13 · 当前唯一切入点：S05 Stage A Codex 准备（已获 learner 同意）

**先读 [S05_BENCHMARK_DESIGN.md](S05_BENCHMARK_DESIGN.md)，再按 [S05_CODEX_HANDOFF.md](S05_CODEX_HANDOFF.md) 在原本地 Codex Local checkout 准备脚手架。** 本轮不跑 GPU、不过早归因、不改 learner-owned Kernel、不擅自提交/推送本地源码。

- Stage A：N1024 CUDA/backend/资源预检 → N4096/Ksel8，比较高效 SDPA Dense、Sparse Main 和真实 C03→C04 Joint；三种主要计时边界（Normal、Single Graph、Batched Graph）与 Triton benchmarking 交叉核对；
- Hot L2、计时外 read-only eviction attempt、Rotating inputs 分开记录；**cache eviction 未经证据验证不得宣称完全 Cold**，更不得在 Joint 内部清理 L2。
- S04 两组本地 raw-run 目录、exit_code/source_snapshot 的只读 inventory 与 S05 脚手架并行进行；已有 stdout correctness Review 不等于远端 raw evidence 完整归档。
- Stage B（N1024/4096/8192、Ksel8/32、有效 density）与 C（代表性 TTGIR/PTX/NCU）仅保留后续合同；等 Stage A 真实 Review 后另行解锁。Chapter Gate 仍 pending。

以下原 S04 历史计划仅留作可追溯记录，**不要从旧的 B>1 首题重新执行**。

## 2026-11-12 关闭时的恢复清单（历史快照）

1. **已收口 S01–S03**：S01 ownership/S02 dataflow 设计已完成；S03 Kernel、Host 和 `n34`/`n256` 原始正确性证据已归档（commit `56a3fad`）。保留这份正确性基线，不重写 Kernel。
2. **先做短复习（10–15 分钟）**：打开 [S03 Error Review](../../../../learning/phase3/C04_S03_LEARNER_ERROR_REVIEW.md)，闭卷完成 R1（Head/Token/M 轴）、R3（Slot→Block→Token）与 R4（Load/Score/数值安全 Mask）；只记录真正的阻塞点，不把忘记 API 当机制错误。
3. **再讨论 S04 最小验证序列**：先明确 `B>1` 等固定 Fixture 未覆盖项，再确认真实 C03 producer 输出的 `block_ids/valid_count` 与 C04 consumer 合同并接入；之后考虑 full-support 对照 Dense。先设计和诊断，不提前声称动态链路 PASS。
4. **S05 后置**：只有 S04 正确性收口后，再做 TTGIR/PTX/资源分析、受控 Sparse Main 与 Dense GPU baseline 性能及 Index/Selection/Main 总账。

**历史停止位置**：上述清单是 2026-11-12 晚的快照。2026-11-13 已完成 R1/R3/R4 并正式启动 S04；当前以 [S04 Start Card](S04_START_CARD.md) 为执行入口，不再重复旧清单，不推进 C04 Gate。

## 当前唯一切入点（2026-11-13 · S04 已启动）

1. **首个动作：B>1 设计检查**。先由 learner 解释 `Program ID → (b,qtoken,hkv)` 与 Q/K/V/metadata/O/LSE 的 Batch Offsets。已有 `sparse_main_forward` Grid 随 B 变化；尚未证明 Batch Stride 及读写完全正确。不得用代码正确性推测代替真实实验。
2. **再最小扩充 Fixture 并亲自跑**：在现有 `n256` Case 基础上只将 B 从 1 提高到 2，保留 `BLOCK_N=block_size=16, D=64,G=8,Ksel=2`；同一 Kernel 和 Host entry，使用两份冻结 Oracle，保留完整 raw-run。
3. **随后动态 C03 producer**：Index → Selection → Main，确保 metadata 的 shape/dtype/semantic prefix 一致；对同一真实 metadata 比较 O/LSE；最后核对 full-support Dense 语义。不做新 Kernel、profiler/benchmark 或 Gate 预判。

当前入口：[S04_START_CARD.md](S04_START_CARD.md)。回访记录：[S03 Error Review](../../../../learning/phase3/C04_S03_LEARNER_ERROR_REVIEW.md)。

## 2026-11-13 更新：Corner Cases 先审查、后统一测试

Learner 明确要求**先回到原始课程 TASK 的 S04/Chapter Gate，而非自行扩写 Corner Case 检查清单**。现按课程原定 Case（Query-specific support、canonical metadata、causal/tail、GQA 多 shape、真实 C03 Index→Selection→Main、Full Support→Dense、数值误差）审查：前四项已有 S03 固定 Fixture 的实际证据，后两项仍需设计/验证；B>1 只是可选的最小额外边界，不是原始 Gate 单列必做要求。静态已发现 C03 main 使用 block_size=64、C04 Kernel 的选块展开固定用 BLOCK_N=16 的接口风险。审查记录见 [S04 Course Case Audit](S04_CORNER_CASE_AUDIT.md)。**所有 Case 先由 learner 参与分析并达成方案，最后统一修改 Host 和测试；此时绝不启动 GPU 或宣称 PASS。**

## Step 5 · 本地 Codex 工程准备入口（2026-11-13）

Step 1–4 的关键学习判断已在本章 progress 记录；Step 4 learner 明确指出统一选入所有 Block 的 Full Support 不能证明 Selection 正确。导师不再让 learner 处理 Glue/Fixture，已准备正式 [S04_CODEX_HANDOFF.md](S04_CODEX_HANDOFF.md)：
- Case E: B2/N34、block_size=16，真实 C03 Index→Selection 产出 Metadata，C04 与两份冻结 Oracle 对同一 Metadata 比较；
- Case F: B1/N34、block_size=16、Ksel3，合法 canonical Full Support 与 Dense Causal 语义对照；
- 只允许本地 Codex 准备 Host/Fixture/Runner、最低限度 Host 参数校验；先停在代码 review，不擅自 GPU 执行/提交 learner 源码。Learner 亲自运行与观察真实 raw-run，再开展 Step 6 归因与 Review。

## 章节实施顺序

| Unit | 前置条件 | 完成本单元的实际产物 | 下一单元的唯一切入点 |
|---|---|---|---|
| S01 System/Ownership | C03 Gate PASS、P2 Oracle 可读 | learner 主导模块图、shape ledger、CTA ownership 决策记录 | 将被选方案转成按 token 的地址、mask、softmax ledger |
| S02 Fixture/Kernel Design | S01 设计确认 | 一个小 fixture（非空、多 Query support 不同、local/causal/padding），Kernel 签名与最小 Host/Raw-run 设计 | 单个 learner-owned Kernel TODO，Codex 准备机械 Host，禁止预填核心算法 |
| S03 Fixed-Support Correctness | S02 接口与 tiny expected 已核对 | 一份 Triton Kernel，最小固定支持集下 O/LSE 对冻结 Oracle 的 raw parity | 加入最少必要边界 + 多 shape |
| S04 Generality/Integration | S03 已核对 | GQA 映射、不同 Query support、mask/tail/空 slot、多形状；然后接 C03 动态 block_ids/valid_count 并核对 | 冻结正确性基线，进入性能测量设计 |
| S05 Performance/Gate | S04 验证完成 | GPU Dense vs Sparse Main 及 Index+Selection+Main 分段/Joint raw timing；必要 NCU 与 learner-led 归因；Gate 复盘 | 完成 HANDOFF 后准备 C05 |

## Intra-CTA Parallelism 的嵌入式学习约定（2026-11-11 补充）

- **S02 机制/设计**：对一个确定的 `Q[G,D] @ Kᵀ[D,BLOCK_N]` 和在线 `m/l/acc`，区分逻辑元素数、CTA 线程/Warp 数、实际协作与 reduction 轴；说明同 Tile 可并行、跨 Tile 最小实现为何顺序更新。Learner 先画出数据/依赖，warp 数和 layout 留待设计与实测。
- **S03 实现**：在唯一 learner-owned kernel 内实现 Tile 内 QK/reduction/PV 与跨 Tile 在线状态，能指出编译器负责的映射和尚需核验的物理布局；不以 API 编写成功等同硬件理解。
- **S05 原始证据**：结合资源报告、TTGIR/PTX 与受控性能证据回答一个实际 CTA 内并行/资源问题；仅在必要时做定向 NCU，不另开矩阵式调参或独立 Gate。
- **C05 深化**：沿已验证的 Forward 路径考察 group reuse、Warp/布局/片上资源取舍。复杂 warp specialization、异步流水线、跨 CTA Split-K 按后续真实需要决定，不列为 C04 前置。

## 本章风险与缩范围规则

1. **Highest risk：Query 间 selected blocks 不一致**。S01 决定数据/CTA ownership，不能先写一个所有 Q rows 共用同一 K Tile 的错误实现。
2. **Numerical risk**：冻结 P2 PyTorch Reference 的 dtype/rounding 与 C02 FP32 online state 不完全一致。S02 先测明比较合同，不改 Oracle、不用过度严格的 bitwise 误判。
3. **Mask correctness**：`-1` slot、N 尾块、causal 不可见 token、局部强制入选，Score 无效位置必须不参与 softmax；有限行不能被 masked tile 的 `-inf - -inf` 造成 NaN 污染。
4. **Physical cost**：单 Query CTA 可能浪费 MMA 与减少复用，多 Query CTA 可能引入 irregular lane/layout、重复加载与更高片上资源。先做可验证 Baseline，优化延期由实测决定。
5. **Experiment hygiene**：沿用现有 A4000/SM86、PyTorch/Triton 环境；先检查当前版本与可用性，不擅自安装升级，不预先运行 GPU；Raw evidence 保留真实命令、环境、源码快照和失败记录。

## 历史 S01 启动清单（已完成，不再执行）

1. 读 [START_CARD](S01_START_CARD.md)，由 learner 无提示恢复一行 selected-token support；若需要最小提示，再补相关机制。
2. 讨论 A/B/其他 CTA ownership，可画工作分配及 dataflow，拒绝未经设计确认的完整 Kernel。
3. 决定一套固定 fixture 和 S02 的唯一实验范围；真实设计决策再写到 [findings](findings.md)。
4. S01 复盘通过后更新 chapter progress，并明确 S02 给 Codex 准备什么；运行仍由 learner 发起。

**历史边界**：上述清单是 S01 启动时的记录，S03 Handoff 也是实现前的历史合同；S03 实际 Kernel 与两套 GPU correctness 已在 2026-11-12 归档。下一次从上方的 S04 准备入口继续，不重新运行脚手架准备任务。
