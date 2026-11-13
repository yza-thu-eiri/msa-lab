# P3-C04 · Execution Plan

## 2026-11-13 · 最新有效入口（覆盖下方历史 S04/S05 准备文本）

**当前任务：[S05_ISOLATED_START_CARD.md](S05_ISOLATED_START_CARD.md)**。历史 N1024 Preflight 和四轮 N4096 混合 Stage A 已实际运行并 Review； learner 明确要求先建立干净的单对象 GPU 基线，不直接执行 Stage B 全矩阵。

本地拉取最新 `learn/phase3` 后，运行 `bash runs/p3_c04_s05_performance/run_stage_a_and_push.sh`；默认 Main / Dense / Joint 各起**独立 Python/CUDA 进程**、自身 Graph 预热、单对象 Hot Event 测量；Shell 自动运行前/后 pull、仅当次 run 目录 commit/push/远端核验。**新方案仅完成源码准备，尚未 GPU 执行/验证**。

Review 单对象每轮结果后，按 [S05_STAGE_B_C_EXECUTION_AUDIT.md](S05_STAGE_B_C_EXECUTION_AUDIT.md) 逐级执行 N/Ksel Scaling。**同一参数化 Harness 已覆盖 N1024/4096/8192 × Ksel8/32，但尚未做过新版本 GPU 实跑**；每次只测一个配置，不强制跨运行重复。N8192 正式计时前必须先单独 `--smoke-only` 并经 learner Review，再显式 `--acknowledge-large-n`；Stage C 的 TTGIR/PTX/NCU 独立于正式计时。C04 Chapter Gate pending。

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
