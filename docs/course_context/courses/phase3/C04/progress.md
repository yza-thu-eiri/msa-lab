# P3-C04 Progress

## 2026-11-18 · Chapter Gate 正式关闭（PASS）

- learner 明确认可七阶段完整技术复盘及原 TASK 六项验收结论，并要求记录个人能力短板和行为后关闭 C04；[HANDOFF](HANDOFF.md) 为稳定收口入口。
- 归档个人能力/真实行为、导师摩擦、后续训练动作到 [C04 Learner Notes](../../../../learning/phase3/C04_LEARNER_NOTES.md) 与 [Learner Curriculum Profile](../../../LEARNER_CURRICULUM_PROFILE.md)。不将短期理解当长期独立保持证据。
- 冻结 C04 baseline 与 planning workspace；不重跑 GPU、不修改 learner-owned Kernel / Oracle / raw evidence、不开展新优化或官方设计对照。C05 下一步待备课，不自动激活。

## 2026-11-18 · 七阶段完整复盘与验收审查

- Learner 要求回顾全部实际学习内容而非只压缩至原 TASK：Ownership、Tensor Dataflow、实现与 Oracle、Benchmark 与算量、GPU 执行机制、指令级性能调查、架构推演七阶段均已讨论完毕。静态 Head 归属与动态 per-token/group Support 的区别由 learner 自述确认。
- 原 TASK 六项证据逐项核对，见 [HANDOFF / Gate Review](HANDOFF.md)；S04 E/F 原始日志已可访问，成功 SourceCounters 已替代历史失败 blocker。学习证据及未决边界保留在 [C04 Learner Notes](../../../../learning/phase3/C04_LEARNER_NOTES.md)。
- 本轮不新增 GPU 运行、Kernel/Oracle 变更或优化实验；延期项分配至 C05/C06/P4 及研究账本。最终 learner 明确确认之前，CURRENT_STATE 不改为完成、不激活下一章。

## 2026-11-14 · Stage B2 unattended batch collection integration started

- learner 要求先同步 `5dc8ed` 后继续；已在原始 Local checkout 的 `learn/phase3` 用 `git merge --ff-only` 完成，并由正常 `git fetch origin learn/phase3` 回读：HEAD 和远端均为 `5dc8eda`。
- 本轮目前只进行 batch 工程的 CPU-only 兼容性/安全性准备；尚未启动 G3 GPU、Triton JIT、NCU、NSYS 或正式 Benchmark。
- CPU-only integration regression 已通过：28 个 B2 unittest（含临时 bare remote 的 alternative-index commit/push、resume 未归档 run 检测、timeout 进程组终止），`py_compile`、`bash -n`、`git diff --check`、实际 `run_preflight.py` PASS 与 `b2_batch_collect.py --plan` 均通过；preflight 报告 `gpu_actions_executed=0`。

## 2026-11-14 · Stage B2 G2 Main N8192/K8 NCU Evidence Review

- learner 亲自运行 `g2-task main-n8192-k8 --acknowledge-g2`，生成 `b2-20261114T070115.683073Z-ncu-n8192-k8-main-default-deeeda8c`；执行 Git `e16d959`，RTX A4000/SM86，子进程 exit0、validator PASS，raw scene 约 2.6 MiB。
- 只读核验：14 个 run 文件与 validator 清单 SHA 一致，6 份 source identity 与当前 checkout 一致；原生 report 210,282 bytes 可读，CSV 唯一 row 命中 `sparse_main_forward_kernel`，八个定向 Section 完整，实际 17 replay passes，没有 silent metric reduction。
- 人工回读目标身份和关键指标层 PASS；可选 `smsp__pcsamp_sample_count` 未采集的 NCU 规则 warning 原样保留。报告只覆盖 Main，NCU 3.519 ms replay duration 不替代 Stage B Hot Graph latency，不据此完成归因。
- 完整审查：[S05_B2_G2_MAIN_N8192_K8_NCU_REVIEW.md](S05_B2_G2_MAIN_N8192_K8_NCU_REVIEW.md)。未运行其余 G2/G3、未修改 Kernel/Reference/raw validation 或 `CURRENT_STATE.md`。

## 2026-11-14 · Stage B2 Profiling Capture Preflight 启动

- learner 授权在原 Local checkout 上进行一次受约束同步。同步前核对 `pwd`、toplevel、`learn/phase3`、worktree 与 dirty state；保存全部 modified/staged/untracked 路径、工作树 SHA-256 和 Git index entries。
- `git fetch origin learn/phase3` 后确认 `HEAD=e4c5f62` 是 `origin/learn/phase3=0ea1610` 的祖先，远端 9 个变更路径与所有本地变更路径交集为空；`git merge --ff-only origin/learn/phase3` 成功。
- 同步后 branch/head/remote 为 `learn/phase3` / `0ea1610479b7e9b6e97247b9683361ce06cb50fc` / 同一 SHA。同步前后本地路径集合、文件 SHA-256、staged index entries 均由 `cmp` 验证一致；未 stash/reset/clean/checkout/rebase/commit/push，也未创建 worktree。
- 已恢复仓库、课程与 profiler 调查合同；本轮采用 chapter-local `planning-with-files`，只做 CPU-only/static/mock G0。当前开始只读审计现有 Harness；尚未创建 profiling driver，尚未运行任何 GPU/JIT/profiler workload。
- 已静态审计 `benchmark_stage_a.py`、`benchmark_isolated.py/suite.py`、自动Git runner、协议及三份learner Kernel入口；确认producer/target、Graph node、Flash-only Dense和Timing复用边界。
- 已执行CPU-only profiler CLI元数据检查：NCU/NSYS版本、sets/sections/help及`nsys status --environment`；未向任何profiler传目标程序。记录到的限制为WSL system-wide CPU profiling/LBR/高精度IP sampling不可用，GPU counter/Graph/metrics能力尚未实测。
- 新增 `runs/p3_c04_s05_performance/b2_capture/` 12份工程/合同文件和Preparation Report；plan层为stdlib-only，真实PyTorch/Triton/CUDA target隔离到`gpu_target.py`，执行需要`--execute + --gate + --acknowledge-gpu-smoke`，G1进一步锁死N1024/K8 Main。
- 最终G0 evidence：`py_compile`、`bash -n`、JSON解析、`git diff --check`均exit0；`run_preflight.py` PASS并展开61个enabled计划，Timing/NCU/optional NCU/NSYS=`30/18/4/13`，历史Timing只读发现30/30且无损坏；10个unittest全部PASS。非法CLI/缺ack/缺报告/损坏manifest/失败现场/Run ID覆盖均fail-closed。`torch/triton`未import，GPU actions=0。
- 本轮末再次用同步前快照复核用户dirty文件内容SHA与staged index entries均未变化；learner-owned与Frozen source status为空。未运行GPU/JIT/profiler workload，未修改历史raw evidence/CURRENT_STATE，未commit/push。
- G0最终状态为`READY_FOR_GPU_SMOKE`；下一轮唯一建议命令及原始结果Review顺序见`b2_capture/PREPARATION_REPORT.md`和`README.md`。

## 2026-11-10 · 预备阶段（历史时点：当时未激活）

- [x] 核对当前 `learn/phase3` 的 C03 HANDOFF、P2 `gathered_sparse_gqa`、`masked_dense_gqa`、`support.py` 与课程 C04 Gate 合同。
- [x] 拆分 S01–S05 的学习目标、验收、依赖及明确不做的工作。
- [x] 准备 S01 Start Card、最小 hand fixture、Codex 本地安全同步入口和章内任务/规划文档。
- [ ] S01 learner 设计与 CTA ownership 决策（当时未开始，现已完成 Review；见下方 11-11 记录）。
- [ ] S02 Kernel / Host/fixture 设计与脚手架（当时未开始；后续 S02 设计已收口，但 Host/Kernel 仍属 S03）。
- [ ] S03–S05 GPU 编写、正确性、动态集成、性能/Gate（均未开始）。

**无 C04 Kernel、无新 A4000 实验、无测试通过证据；C04 不因本次备课自动激活。** 本地 working tree 已由 learner 口头确认无未提交修改，但本轮仅操作远端 GitHub，未读取/更新其本地状态。开工当天如需 Codex，按 START_CARD 检查当前 HEAD 并安全 fast-forward。

## 2026-11-11 · S01 正式开始；架构讨论完成初稿，待 Review 确认

- learner 正式宣布启动 P3-C04 S01；`CURRENT_STATE.md` 已单独激活该学习状态。
- 与 learner 讨论 C03→C04 producer/consumer、按 GQA group 的 CTA output ownership、不同 Query 的不规则 support、CTA 内 Key Tile 循环、online m/l/acc 以及 CTA 内/间并行性区别。
- learner 主动提出以 (b,q,hkv) 为一个 CTA、组内共享 K/V 的候选，并指出 block_size 和 softmax 更新粒度不应被无依据绑定；讨论后保留性能未决假设。
- 本次知识复盘与可恢复 shape/ownership 决策详见 [findings](findings.md) 2026-11-11 段。**尚待 learner 确认正式 S01 收口，不标记通过、也不自动推进 S02。**
- 未写 C04 Kernel、未运行 GPU/测试/Profiler、无新数值正确性或性能证据。

## 2026-11-11 · S01 Review 收口，启动 S02（设计阶段）

- Learner 已复核 S01 的模块边界、group CTA ownership、循环 Key Tile、online state 与跨 CTA/CTA 内并行差别；在被询问是否确认设计并进入 S02 后，明确要求先检查 Intra-CTA Parallelism 教学安排，“然后继续”。据此确认 S01 架构 Review 完成；不等于 C04 Chapter Gate 通过。
- 核对 C04 TASK、task_plan 和长期课程表后，将 intra-CTA 的逻辑 Tile→Warp/Lane、Reduction/状态依赖、后续 IR/性能证据分别嵌入 S02/S03/S05。细节见 [findings](findings.md) 的 2026-11-11 Review 段。
- S02 已开始的范围仅为手算/dataflow 和设计。尚无 Kernel、GPU/编译运行、正确性或性能证据。

## 2026-11-12 · S02 Design Review 完成，转 S03 learner-owned 实现入口

- Learner 自己完成了 N11/q9 的 token 展开和 causal/tail/padding mask；指出 Load/Score mask 可共享逻辑判据、仅填充值不同；此前已系统学习轴视角，故未重复验证基础 broadcasting/stride 算术。
- S02 经对话确定 D1–D5：`(b,q,hkv)` owner、`range(valid_count)` 循环一数学 Block/轮、QK/PV 使用 `tl.dot`，online m/l/acc 逐 group-head 状态、FP16 输入 + FP32 online、候选 `BLOCK_M=16,BLOCK_N=16,D=64,num_warps=4` 与 N34 主 Fixture。Learner 理解 `acc[G,D]` 是对 V 的加权累计而非 Key 位置信息；识别小 G 可能导致矩阵计算 M 轴 Padding/利用率问题及 KV-outer 作为后续候选的取舍。
- Learner 回答“可以，问题不大”，接受纸面 D4+N34 真实 Fixture 的双层设计，授权收束 D5 并进入 S03 的实现准备。完整手算/地址/fixture/状态合同记录在 [findings](findings.md) 同日段。
- **没有写 Kernel、Host、运行 GPU、编译或性能实验，当前只有设计证据；S03 需要本地 Codex/learner 执行，核心源码仍由 learner 主导。**


## 2026-11-12 · S03 Codex Handoff 准备完成

- 核对了 C04 当前 TASK/plan/findings/progress、C03 HANDOFF 与 Selection producer、C02 HANDOFF 与 Dense FA2 learner-owned 源码、P2 gathered/masked Reference、support contract、仓库 AGENTS/COACHING_PROTOCOL。
- 新增 S03_CODEX_HANDOFF.md：明确 C03 Index/Selection 与 C04 Main 的边界、单 Kernel 内部 fusion 与不做跨阶段 fusion 的区别、C02 代码复用方式、P2 Oracle、C03 metadata int64、Host/Kernel I/O、N34 固定支持集 Fixture、Codex 权限边界及可直接使用的启动指令。
- 新增 docs/learning/phase3/C04_LEARNER_NOTES.md：整理 S01/S02 的核心心智模型、learner 曾出现的 D/acc 误区与修正、轴关系、Mask/Online State、延后假设和证据边界。
- 更新 CURRENT_STATE active_task 指向 S03 handoff；更新 TASK、task_plan 与历史 S01_START_CARD，避免旧的 ready_not_active/S01 未开始说明误导 Codex。
- **本轮只整理 Git 文档；没有新增/修改 Kernel 或 Host 源码，没有编译、测试、GPU 运行、benchmark、profiler，也没有生成 raw-run evidence。**
- 下一步：本地 Codex 在确认 learn/phase3 和工作区安全后，只准备机械 Fixture/Host/Oracle/runner 与单 Kernel TODO 骨架；learner 亲自完成核心 Kernel 并运行实验。

## 2026-11-12 · S03 机械脚手架已准备，等待 learner 实现核心 Kernel

- 开工时原 checkout 位于旧实验分支，且有未提交的 `.vscode` 用户配置；未 stash、reset 或覆盖这些文件。远端 fetch 后确认 `origin/learn/phase3@c582315` 已激活 C04 S03，随后将脚手架直接保存在原仓库目录的 `learn/phase3` 分支中。
- 新增 `runs/p3_c04_sparse_main_learner/sparse_main_experiment.py`：固定 N34 Fixture、Host 窄合同检查、两份冻结 Oracle、O/LSE 误差报告、输出分配与一个 `KERNEL_READY=False` 的单 Triton Kernel 入口。
- 新增 `runs/p3_c04_sparse_main_learner/run_experiment.sh`：为 learner 后续真实运行保留唯一 raw-run 目录、命令、环境、源码快照、`nvidia-smi`、完整 stdout/stderr 与退出码。
- Kernel 中 Program ID mapping、Q/K/V 地址、Selected Block Gather、causal/tail Mask、QK、Online Softmax、PV 与 O/LSE stores 全部保留为 learner TODO；未修改 C02/C03 Kernel、冻结 Reference 或 backend/model 集成。
- 一次只读 worktree 状态检查曾把外部 worktree 路径误作当前仓库 pathspec，Git 返回 `outside repository`；随后改为以该 worktree 自身作为工作目录检查，未产生文件修改。
- 静态分段查看时因 `sed` 窗口首尾重叠，误以为两行内容重复；最小删除补丁被 `apply_patch` 上下文校验拒绝。随后用带行号的非重叠窗口确认源码没有重复，未对实验逻辑作修改。
- **本轮没有运行 Python、GPU、Triton compile/warmup、测试、benchmark 或 profiler；没有 raw-run、correctness 或性能证据。S03 尚未完成。**

## 2026-11-12 · S03 Host/Fixture 最小参数化

- `sparse_main_forward` 原本已从输入 Tensor 推导 B/N/Hq/Hkv/D；本轮只把写死在 Fixture、metadata 日志和 sample query 中的 shape 提取为 `FixtureConfig`，不改变单 `(b,q,hkv)` CTA ownership。
- 默认 `--case n34` 保留原 N34 metadata；新增可选 `--case n256`：B1/N256/Hq32/Hkv4/G8/D64/block16/Ksel2，共享候选 BLOCK_M16/BLOCK_N16/4-Warp。
- N256 metadata 每行包含 local block；local>0 时再选择一个随 query/hkv/batch 变化且严格更早的 remote block，因此有效前缀升序、无重复、非空，并且不假设不同 Query 共用 support。
- Kernel 入口与 learner TODO 区段修改前后 SHA-256 均为 `0706e5dd70048401d56a6565c0650a99d9c3faf82cfb1bfa501e4e1707b1001e`；没有新增 Kernel 或实现任何核心计算。
- **本轮未运行 Python、GPU、编译或测试；两套 Fixture 目前只有静态合同检查，没有 correctness/performance evidence。**

## 2026-11-12 · S03 learner 首版 Kernel 完成后的 Host 适配

- learner 已在既有单 Query × GQA Head Group CTA ownership 下完成首版 Sparse Main Kernel；本轮只核对 Kernel 签名与 Host launch 的 shape、scale、stride 和 grid 参数顺序。
- 将脚手架门闩改为 `KERNEL_READY=True`，并更新 Host grid 注释，使其与 learner 已实现的 `(b,qtoken,hkv)` Program ID 展开一致。
- 适配前后 Kernel 区域 SHA-256 均为 `2ca23ad969eace60f8044cceb36ffad8307cfa0a1b288fe58cc9e67d768ed60f`；未修改 learner Kernel 函数体、CTA ownership、冻结 Reference 或 C02/C03 Kernel。
- **本轮仍未运行 Python、GPU、Triton compile/warmup、测试、benchmark 或 profiler；正确性尚待 learner 首次运行产生 raw evidence。**

## 2026-11-12 · S03 Correctness Checkpoint 归档

- learner 在 RTX A4000 / SM86 上亲自运行同一个 learner-owned Sparse Main Forward；环境为 Python 3.12.13、PyTorch 2.11.0+cu128、Triton 3.6.0、CUDA runtime 12.8。两次运行均保留 command、environment、`nvidia-smi`、源码快照、完整 stdout/stderr 与 exit code。
- `n34` raw-run `20261112_223457_IImccs`：`B1/N34/Hq4/Hkv2/G2/D64/block16/Ksel2`；两份冻结 Oracle 的 O/LSE mismatch 均为 0，Kernel O/LSE mismatch 均为 0，O max abs error `3.25202942e-04`，LSE max abs error `4.76837158e-07`，exit code 0，最终状态 PASS。
- `n256` raw-run `20261112_223640_nPTz5c`：`B1/N256/Hq32/Hkv4/G8/D64/block16/Ksel2`；不同 `(q,hkv)` 使用不同 canonical support，两份冻结 Oracle 的 O/LSE mismatch 均为 0，Kernel O/LSE mismatch 均为 0，O max abs error `3.31938267e-04`，LSE max abs error `4.76837158e-07`，exit code 0，最终状态 PASS。
- 当前实验源码及两份运行快照 SHA-256 均为 `aad973cfd30f3ea459c01730a89c7ec9e57c8e997ea6573db52f1c1dc86f7ad0`；其中 learner-owned Kernel 区域 SHA-256 均为 `2ca23ad969eace60f8044cceb36ffad8307cfa0a1b288fe58cc9e67d768ed60f`。归档过程未改写核心算法。
- **证据边界**：本 Checkpoint 只确认固定 Host metadata 下两套 Fixture 的 O/LSE correctness；尚未 benchmark、Profiler、TTGIR/PTX/资源分析，也未接入真实 C03 Selection producer。C04 Gate 未通过，S04 未激活，active task 仍保留在 S03。


## 2026-11-12 · 当日文档总结、复习归档与下次入口同步

- **Correctness 基线保持不变**：S03 实现与 `n34`/`n256` 的两份 Oracle + Kernel O/LSE mismatch=0、exit=0、源码快照均已在 `56a3fad` 归档，今日无新 GPU 运行，也未重新修改核心 Kernel。
- **及时反馈正式归档**：[S03 Learner Error Review](../../../../learning/phase3/C04_S03_LEARNER_ERROR_REVIEW.md) 保存真实错误、能力缺口、教学改进、R1–R8 复习题和间隔计划（先前已提交 `03bd194`）。`AGENTS.md` 新增的长期规则（`a66187c`）要求学习反馈必须入 Git 并做远端回读，不能只留聊天或本地附件。
- **文档一致性清理**：更新 [task_plan](task_plan.md) 的下次入口、[S03 Handoff](S03_CODEX_HANDOFF.md) 的历史标识、[Learner Notes](../../../../learning/phase3/C04_LEARNER_NOTES.md) 的实际 S03 证据边界，并在 [findings](findings.md) 提取核心教训。历史阶段原文保留，不用当前结果覆盖历史记录。
- **明天恢复顺序**：先 10–15 分钟闭卷 R1/R3/R4，再以最小范围规划 S04：补 `B>1` 等固定 Case 盲点、接真实 C03 metadata Producer、观察 O/LSE parity；full-support Dense 对照之后再做。S05 Profiler/性能/IR 不前置。
- **状态与权限**：只做仓库远端文档整理，不在本地 checkout 操作、不改 `.vscode` 用户文件、不新增 GPU 运行。保持 `status=p3_c04_s03_correctness_checkpoint_archived`、`active_task=S03_CODEX_HANDOFF.md`（历史恢复入口），S04 未激活、C04 Gate 未通过。


## 2026-11-13 · R1/R3/R4 间隔复习收口，S04 设计正式启动

- R1：Head 2/3、真实 Q `[2,64]` 与 Head-M 轴独立正确；“计算 Tile”术语经澄清后明确物理 `[16,64]`。
- R3：原回答混淆了 Slot/Block 和 Tail/Causal；learner 明确表示看错题、已理解并要求放行；按用户要求收口，不冒称重新独立作答成功。
- R4：非法 K 的 Score=0 会将 `exp(0)=1` 计入分母；Padding Head Score 全 `-inf` 时 `-inf-(-inf)` 导致 NaN。两题独立解释正确，**R4 绿/PASS**。详细可追踪记录见 [S03 Learner Error Review](../../../../learning/phase3/C04_S03_LEARNER_ERROR_REVIEW.md)。
- Learner 明确要求继续，开始 S04 **设计阶段**；新增 [S04 Start Card](S04_START_CARD.md)。首个学习动作先恢复 `B>1` 的 Program ID 与 Batch Offset 映射，随后才是 Host Fixture 扩展、真实 C03 producer 集成。
- 今日这一更新仅为远端文档与学习状态；没有新增 GPU 测试、没有修改 S03 Kernel，不把 S04 设计开始记作 S04 correctness 或 C04 Gate PASS。


### S04 · B>1 映射的首轮 learner 判断与静态代码核对

- Learner 主动指出：`program_id → b_id/qtoken_id/hkv_id` 的解码已按 `N*Hkv` 通用分组，理论上 B>1 不应要求修改 Kernel；因此不必把已做对的映射当作新的实现题。**这一判断成立**。
- 逐段只读核对 `runs/p3_c04_sparse_main_learner/sparse_main_experiment.py`：Q、K、V、`block_ids`、`valid_count`、O、LSE 的地址表达式均包含对应 `b_id * *_stride_b`；Host Grid 已为 `(B*N*Hkv,)`。现有 `make_canonical_metadata` 的非 n34 分支已使用 batch 产生不同 remote block。这是**静态代码核对，不是 B2 正确性证明**。
- 下一个最小动作是仅扩展 Host Fixture（例如 `n256_b2`：B2/N256/Hq32/Hkv4/D64/block16/Ksel2）并以原两份冻结 Oracle 验证**全部 batch** 的 O/LSE；现有误差计算覆盖整个 Tensor，但样例打印仅 `b=0`，B2 诊断最好加一个 `b=1` 样例。不改 learner-owned Kernel，不把 B2 预先标记 PASS。


### S04 · Corner Case Review 工作顺序调整（learner 指定）

- Learner 否定“B2 静态映射正确后立刻添加 Fixture/运行”的顺序，要求**先把全部 Corner Cases 一个个分析当前代码适配性，最后统一修改与测试**。已采纳，不改 Kernel 或 Host，不新增 GPU evidence。
- 审查总表与 C1 Batch>1 静态结论、C2 GQA 边界初步分析归档到 [S04 Corner Case Audit](S04_CORNER_CASE_AUDIT.md)；C3–C9 状态只是初步判断，须继续逐案复核。所有 PASS 结论必须等待最终真实 raw-run。


### S04 · 原课程 Case 收敛（learner 要求纠偏）

- 用户明确指出：此前自行扩张 C1–C9/G1/G16/Ksel 多组合不是原课程的 Corner Case 范围；应回读 `C04/TASK.md` 与 Chapter Gate，仅对实际要求的 Case 逐项共同分析，全部讨论完成后才统一设计与运行。
- 已重新建立课程内分类：既有 n34/n256 覆盖 Query-specific support、GQA、`valid_count/-1`、causal/local/tail；S04 剩余核心证据为真实 C03 Index→Selection→Main 和 Full Support→Dense。B>1 作为可选多 Shape 变形，不单列为必做 Gate。
- 静态发现 **重要接口风险**：C03 Index/Selection 的默认 main 配置是 block_size=64，而 C04 Kernel `ktoken_ids=n_slots+BLOCK_N*blk_id`、`BLOCK_N=16`，直接将 C03 main 的 metadata 交给当前 C04 会错误解释数学 Block。解决方式须先讨论共同配置/映射，不能先做测试或擅自修改 learner Kernel。
- 更正后的范围/代码适配账本：[S04 Course Case Audit](S04_CORNER_CASE_AUDIT.md)。本轮仅文档与静态审查，无新增 GPU 测试/源码 Patch，S04 未完成。


### S04 · 责任分工纠偏（2026-11-13）

- Learner 追问“接口性的不是应该你来做？S04 到底要做什么？”。确认此前导师把 C03 block_size 兼容性、Host/Fixture 拼装和扩展 Corner Case 的工程设计反复交给 learner，属于教学职责划分错误。
- **修正规则**：导师负责实际技术方案、接口兼容、Host/Fixture/Oracle/Runner 的准备与 Codex 授权边界；Codex 在允许范围内做机械实现；learner 仅负责掌握 C03→C04 support 语义、Full Support→Dense 等价性、真实证据解释与必要的排障第一判断，不承担 glue code 或逐一审批接口技术细节。
- **S04 目标不变**：复用 S03 已通过的固定支持边界，完成真实 Index→Selection→Sparse Main 的同一 metadata O/LSE parity，以及 Full Support→Dense 对照；只有必要时补一个多 Shape。性能实验归 S05。
- 只同步文档，没有改 Kernel/Host 或运行 GPU。修订后的入口是 [S04 Start Card](S04_START_CARD.md) 与 [Course Case Audit](S04_CORNER_CASE_AUDIT.md)。


### S04 · Step 1 学习检查：独立 Oracle 与联合链路的证明范围（2026-11-13）

- 学习题：假设 Selection 预期 `block_ids=[0,3]`，却输出仍合法但错误的 `[1,3]`，并且 C04 Main 与冻结 Sparse Oracle 都消费相同错误 metadata，O/LSE 完全匹配。Learner 回答：“不能证明啊，s_id错了，这个是要验证的。”
- 判定：**独立判断正确**：不能以共同错误的 selection 支持集合下 O/LSE 对齐，推断整条 Index→Selection→Main 语义正确；应另外验证 producer 的评分和离散选块。术语微修正：`s_id`（Slot 索引 0/1）本身未错，错误的是各 Slot 中的 `blk_id` 值（Selection 的离散输出）。
- 证据链：在同一真实 `Midx` 下检查 C03 Selection vs 冻结 Selection Reference；Index 另有其独立 Reference/原始证据；C04 在相同 `block_ids/valid_count` 下检查 O/LSE vs 两份冻结 Oracle。既有 C03 Gate 证据可复用，S04 不重做它。
- **Step 1 核心学习点 PASS**（验证对象与 Oracle 依赖关系）；不等于 S04 GPU tests 或 Gate PASS。下一个学习步骤 Step 2：C03→C04 数学 Block/metadata 接口合同。仍未新增 Host/Kernel Patch 或 GPU run。


### S04 · Step 2 学习检查：Producer/Consumer 语义合同（2026-11-13）

- 题面：C03 `block_size=64,blk_id=3,qtoken=255` 将 Block3 解释为 Tokens 192–255；当前 C04 使用 `ktoken_ids=blk_id*BLOCK_N+n_slots, BLOCK_N=16`，实际读取 Tokens 48–63。两者都满足 causal，因此单靠 Mask 不会发现。
- Learner 独立选择 **C：Producer 与 Consumer 对同一个 Block ID 的数学语义解释不一致**。**判定：正确 / Step 2 核心机制 PASS**。明确区分接口的结构合同（shape、dtype、stride、device）和语义合同（Block ID→Key Token 地址）。
- 接口修复、共同 block_size 配置、Host Glue 归导师/Codex 负责；不要求 learner 自己设计接口 patch。后续 Step 3 学习重点是 Index→Selection→Main 的输入/输出与路由 Qidx/Kidx 和主 Attention Qmain/Kmain/Vmain 的区分。
- 本记录只反映教学判断；尚无 S04 新 Host/Kernel 修改或 GPU correctness 证据，不等于 S04 PASS。


### S04 · Step 3 学习检查：Qidx/Qmain 数据依赖（2026-11-13）

- 题目：固定 `Qidx/Kidx`、`Kmain/Vmain`，只改变 `Qmain`，分别判断 C03 `Midx/block_ids/valid_count` 与 C04 `O/LSE` 是否变化。
- Learner 初答：“会啊，Qmain 我的理解是实际输入的 query 到底是啥，这个肯定会变的。”回答未明确区分 C03 的路由输出与 C04 的 Attention 输出，暴露 **Qidx 与 Qmain 的读写依赖尚需澄清**；不能认定 learner 已经断言全部输出都会变化。
- 导师解释：当前课程接口中，C03 Index/Selection 读取 Qidx/Kidx，不读取 Qmain；固定前者则 Midx 和选块不变。C04 Main 读取 Qmain 与固定 Kmain/Vmain 和 metadata，通常 O/LSE 会改变。若后续实际模型共用 upstream hidden state，两类投影可能共同变化，但**不属于这道条件独立的试题前提**。
- 状态：**Step 3 尚待一问最小确认**，暂不判 PASS；没有修改 Kernel/Host，也没有运行 GPU。下一问聚焦“只改 Qmain 时选块是否变化及原因”，之后进入 Step 4。


### S04 · Step 3 follow-up：路由何时真正动态（2026-11-13）

- Learner 对前一题修正为“固定 Qidx/Kidx，只改 Qmain，block 不变”，这一**条件化判断正确**；随后主动追问：“整个过程选中的 Block 到底是否固定？什么变化导致 idx 变化？”并提出“Block 是 group 的路由，和输入 query 激活无关”的待澄清表述。
- 教学澄清：当前课程实现中 `Qidx[B,N,Hkv,didx]`、`Kidx[B,N,1,didx]` 作为显式输入，由 C03 Index 做 QK^T / causal / blockwise max 得 `Midx[B,N,Hkv,Nb]`，再经 local 强制入选和 Top-k canonical Selection 得每个 `(b,q,hkv)` 的 `block_ids/valid_count`。在**同一组 Qidx/Kidx 和相同路由配置/位置**下，它是确定的；不同 token、batch、KV group 通常可选不同支持集，而不是一个 group 的永远固定路由。
- 真实模型可把路由向量与 main Q/K/V 作为同一 upstream hidden X 的不同投影。输入 X 或 Qidx/Kidx、训练权重、query 位置、block_size/Ksel 等变化可改变 Index Score 或候选/预算；**评分变化不必然改变离散 Selected Block**。独立只改变 Qmain（固定 Qidx/Kidx）在当前接口下不影响选块，但不能据此推断现实中输入 Query 激活与路由完全无关。
- 重要机制：区分 (a) 固定路由输入下的一次前向选块结果，(b) 不同 token/输入下的动态路由，(c) `Midx` 连续分数变化与 `block_ids` 离散集合变化。此轮仍为 Step 3 概念澄清，**不额外记独立 PASS 或 GPU correctness**。下一轮可用一个不改变 Top-k 排序的微小 Qidx 扰动例验证其理解，避免陷入新实现任务。


### S04 · Step 3 进一步纠正：真实共同上游与人工独立 Tensor 干预（2026-11-13）

- Learner 追问：“Qmain 指的就是 main 路径上的 Q 矩阵？X 不变时怎么可能单独变？如果输入变化不是应该一起变？”此质疑**成立**，暴露导师把独立模块的人工干预测试和真实共同上游 Forward 混同的教学失误。
- **正确机制（条件化）**：在假设 Qidx/Kidx、Qmain/Kmain/Vmain 由同一 X 经各自参数确定性投影的模型中，X 和参数都固定则两路激活都固定；X 改变通常改变两路激活，Midx 评分可能变化，但 Top-k 离散选块不一定变化。参数更新、其他随机机制或人为单独替换一个 Tensor 才可能在固定 X 时改变部分输入；**不应把独立 Qmain 变化当作正常模型输入变化的例子**。
- **已实现范围**：P3-C03 Index/Selection 当前消费显式 Qidx/Kidx；P3-C04 Main 消费显式 Qmain/Kmain/Vmain 和 block_ids/valid_count。课程尚未实现它们共享 X 的投影模块，因此单独改 Qmain 只是用于数据依赖隔离的**实验性 intervention**，并不能说明真实路由和输入 Query 激活无关。
- **学习纠偏**：尊重 learner 对模型端到端因果结构的判断。将“同一个 X 的模型前向”与“跨模块张量级测试”明确分层，避免以反常实验前提解释常规运行机制。Step 3 依赖已澄清，尚无新增 GPU/Host 源码或测试证据；保持 S04 active。


### S04 · Step 4 不变量审查通过；Step 5 本地 Codex Handoff 已准备（2026-11-13）

- Step 4 学习题：N34/block16/Ksel3 的 Full Support，若所有 q 均填 `block_ids=[0,1,2],valid_count=3`，C04 causal mask 仍可能使 O/LSE 对 Dense 正确。Learner 一句指出：“太简单了，实际上没有测试 block id 的选择性。”
- **判定：Step 4 关键判断正确**。这一方案可能验证数学 token-level causal Attention，但**不验证 C03 canonical Selection**，还可能违反只选当前可见 Block 的元数据合同；即使数值完全一致，也不应将其当作真实动态路由系统的联合正确性证明。
- 进一步明确证据分工：Full Support→Dense 是 Main 的全因果支持集/数值对照，不是专门的 Top-k Selection 正确性实验；真实 Selection 对同一 Midx 的选块正确性由独立 Reference 对照验证。导师承认原练习过于简单，停止重复低信息增益题目。
- **Step 5 准备**：已制定 [S04_CODEX_HANDOFF.md](S04_CODEX_HANDOFF.md)，只安排真实 C03→C04（B2/N34/block16/Ksel2）和 Full Support→Dense（B1/N34/block16/Ksel3）两个新 Host Case；本地 Codex 仅准备 Host/Fixture/Runner，不改 learner Kernel、不运行 GPU。Web GPT 提供方案/审查，learner 执行与原始证据归因。
- **证据边界**：这是学习判断与交接文档；未观察任何 S04 新 GPU 运行、没有 correctness PASS，不能推进 S04 或 Chapter Gate 通过。


### S04 · Step 5 GPU correctness 日志审查：Case E / F 均报告 PASS（2026-11-13）

- 代码基线：local Codex prepared / pushed `514357fdd9b74522d381bbb2d936933ee3e6c1b5`，仅新增 S04 Host + shell runner 和 C04 Host `block_size==BLOCK_N` guard，Triton Kernel 和 P2 frozen Oracle 均未修改；Web 对远端实际源码与 diff 已静态审查通过。学习者亲自于 NVIDIA RTX A4000 (SM86) 运行，环境为 torch 2.11.0+cu128、Triton 3.6.0、CUDA runtime 12.8；本轮依据**对话粘贴 stdout** 审查（尚未直接获得两个 raw-run directory 的 `exit_code.txt` 或 source_snapshot）。
- **Case E** `real_c03_to_c04`：B2/N34/Hq4/Hkv2/D64/Didx32/block16/Ksel2/BLOCK_K32；`Midx[2,34,2,3]` FP32 contiguous，`midx_nan_count=0`；与同一 Midx 下 frozen Selection Reference 的 `selection_mismatch_rows=0`。可见不同 Support：`b=0,q=32,hkv0=[1,2]`、`hkv1=[0,2]`，且不同 Batch/Query 的路由不同；两份 frozen Oracle Output/LSE mismatch 均 0；Kernel Output/LSE mismatch 均 0，nonfinite 均 0；Kernel O 最大绝对误差 `4.87804413e-4`，LSE `4.76837158e-7`；日志末尾 `s04_case_status=PASS`。
- **Case F** `full_support_to_dense`：B1/N34/Hq4/Hkv2/D64/block16/Ksel3，合法 prefix 依据 q 分别为 `[0,-1,-1]`、`[0,1,-1]`、`[0,1,2]`；`full_support_mask_mismatch_count=0`；两份 frozen Oracle O/LSE mismatch 均 0；Kernel O/LSE mismatch 均 0、nonfinite 均 0；Kernel O 最大绝对误差 `4.56333160e-4`，LSE `2.38418579e-7`；日志末尾 `s04_case_status=PASS`。
- 容差：Kernel O/LSE `rtol=atol=0.02`，两份 Oracle `rtol=1e-5,atol=1e-6`。Kernel O 最大相对误差 Case E `1.30008578`，Case F `0.79625088`，但对应绝对误差仅约 `5e-4`，mismatch 0；相对误差高不能直接认定失败，需要检查 reference 近零分母（尚未逐点分析最大相对误差发生位置）。Case E Triton JIT 输出 `_POSIX_C_SOURCE redefined` 编译 warning，但 Case 后续执行到 PASS，未观察阻断性错误。
- **当前判定：两组脚本正文的 correctness predicates 已从提供的 stdout 观察到通过；不把此自动等同 raw-run provenance 或最终课程 Gate 完成。** 两个 run_dir/exit_code、环境与源码快照的实际落盘证据尚未独立核验。Step 6 聚焦对真实误差数值与支持集证据的解释，再决定 S04 Gate 是否收口。未开展 S05 Benchmark/Profiler。


### S04 · Step 6 数值解释完成与 Correctness Review（2026-11-13）

- 学习者看完 GPU 数值报告后先提出逐元素精度 Debug 的正确步骤（定位 outlier → 核对计算路径的输入/输出 → 找到首次差异），随后意识到 Case E 130% 是**最大逐元素相对误差**而非 Attention 输出整体偏差，并主动指出 O 最大绝对误差仅约 `4.88e-4`、属于当前 FP16 数值路径可以理解的量级。导师强调这并非已经证明误差只来自舍入，而是**目前无异常证据，无需为相对误差峰值扩大 Debug**。学习者回答“理解了，继续吧”。
- **S04 计算正确性 Review 已通过（在已观察到的两个 GPU stdout 和既有 S03 两组 raw-run 范围内）**：Case E Selection=0 mismatch、两份 frozen Oracle O/LSE=0 mismatch、Kernel O/LSE=0 mismatch、nonfinite=0；Case F full_support_mask=0 mismatch、两份 Oracle 与 Kernel O/LSE 均 0 mismatch。不同 Batch、Query、Hkv 的真实动态支持集已观察；Full Support canonical 支持集覆盖所有因果可见 token。
- **数值边界**：O 最大绝对误差 Case E `4.878e-4`、F `4.563e-4`，LSE E `4.768e-7`、F `2.384e-7`；`max_relative_error` 在 near-zero reference 上可能被放大，当前尚未逐坐标确认峰值来源，不可宣称“已经证实仅 FP16 舍入导致”。原 Kernel O/LSE rtol=atol=0.02，不宣称更严格误差保证。
- **归档未闭环**：两次 S04 runner 的实际 `run_dir`、`exit_code.txt`、`source_snapshot/` 和环境快照仍未直接核验/提交；这属于本地运行证据归档，不再重复 GPU 测试，也不自动标为“完整 raw evidence 已归档”。保持 CURRENT_STATE 的 S04 active，待检查证据并进行 learner 最终 unit review，再激活 S05。S05 关注总成本/合理 Dense GPU baseline，不做本次计算精度溯源。


### S05 · 计时/缓存/规模合同固化 + Codex Handoff（2026-11-13）

- Learner 明确要求复用 C03 已验证的 Normal/Graph/专门 Benchmark 方法，但指出之前重复输入的 GPU 性能被缓存驻留夸大，强调 **L2 未 flush / eviction** 的影响，并要求 N 足够大以显现 Sparse Main 对 Dense 的收益与完整 Index 成本。本轮确认只准备 Stage A 脚手架，不提前跑 GPU。
- 对 C03 S05_TIMING_ROUND2 真实证据复核：Normal 连续 200 / Single Graph / 200-Joint Graph 是不同提交摊销边界，Static vs Updated 曾混入额外 D2D copy，不能把差值解读为纯 L2；旧 C03 数学 block_size=64 结果不能直接搬到当前 C04=16。
- 已新增 [S05_BENCHMARK_DESIGN.md](S05_BENCHMARK_DESIGN.md) 与 [S05_CODEX_HANDOFF.md](S05_CODEX_HANDOFF.md)：Stage A 目标 N4096/Ksel8，A4000 B1/Hq32/Hkv4/G8/D64/Didx32/block16；先 N1024 编译/Backend/数值预检。Hot、只读驱逐尝试（计时外）、Rotating、Normal/Single Graph/Batched Graph、Triton do_bench 比较；严禁把 Eviction 直接称作经证实 Cold，Dense 必须使用核验后的高效 GPU SDPA/GQA 后端。
- Stage B N1024/4096/8192 × Ksel8/32 与有效 support density、Stage C 代表性编译资源/NCU 是**后续计划，不在本轮执行**。S05/C04 Gate 没有新 GPU 性能证据；S04 两个本地 raw-run 的退出码/源码快照尚未直接核验，Codex 只需 inventory，未经授权不提交本地源码。


### S05 · Stage A Host 静态 Code Review（2026-11-13，commit bed286f）

- Codex Local Stage A Harness 已在 commit `bed286f` 提交：新增 benchmark_stage_a.py、cache_control.py、run_stage_a.sh、PREPARATION_NOTES.md；不涉及 learner-owned Kernel / frozen Reference。S04 Case E/F raw-run 已在原机目录由 Codex 只读校验完备、exit=0 且 9 份源码快照 hash 一致，但 raw-run 本身尚未纳入 Git 归档。
- GPT 静态审查在 `S05_STAGE_A_STATIC_REVIEW.md` 记录：**P0 Hot L2 样本会与 Eviction/Rotating 混排，但 Hot 在每条计时前不显式 prime 同输入**，因此 Hot/Cold 标签不能反映被控制的前置缓存条件；需修复后才能进行 N4096 性能比较。**P1** N1024 preflight `return` 早于 Graph capture，不能宣称 Graph Smoke PASS；shell source snapshot/hash 复制错误未设严格中止，可能有 raw evidence 不完整却 exit0 的风险。附带 SDPA Allocation、Triton benchmark 和 N4096 Reference Scope 解释边界。
- 实际 Host 配置是 18 个 MeasureUnit × Event/Wall 两类 timer，另有 4 个 Triton cross-check；旧口头统计“17 个单元”不准确。**当前状态：S05 Stage A Host 静态 Review 尚未通过，等待 Codex 修 P0/P1；未启动 GPU，Stage B/Chapter Gate 均 pending。**


### S05 · Learner 决定最小化缓存测量修复（2026-11-13）

- Learner 纠正“Hot 每样本 targeted priming”方案，提出更低成本的**同条件分组连续计时**；导师接受并撤销复杂 priming/prepare_order/额外 graph_smoke 设计。见最新 [S05_STAGE_A_STATIC_REVIEW.md](S05_STAGE_A_STATIC_REVIEW.md)。
- 实施合同：每轮按 unit 分组，组前相同地址/路径 warmup；Hot 组连续测 Event 和 Wall，不与 Eviction/Rotating 样本交错；Eviction 组仍须**每一条样本前驱逐**（不计时）；Rotating 单独成组；轮次交替组顺序防止热状态/时钟单向偏差；保留既有 raw sample 字段即可。
- N1024 只称普通 Correctness/Flash SDPA 预检；Graph 的 capture/node/sentinel 验证已置于 N4096 Stage A 真正测时前，无需重复实现 N1024 Graph Smoke。Runner 增加严格采证失败检查仍需执行。未运行 GPU，不能宣称数据缓存已经命中或 P3-C04 Gate PASS。


### S05 · Stage A 最小修复后静态复审（2026-11-13）

- 对 Codex Local commit `b30fd48f30cbce10e845814c209d8cbc502b5dba` 的两文件实际 Diff 进行二轮静态复审：`collect_samples()` 每 round 以 unit 为组、奇偶轮反转、逐组 warmup，Hot 同地址连续计时，Eviction 仍在每条 Event/Wall 前触发、Rotating 分组继续换槽；未引入新测量模式/复杂 priming。
- `run_stage_a.sh` 已使用 `set -euo pipefail`、EXIT trap、立即保存 PIPESTATUS、tee 失败隔离与可观察环境采集 warning。源码快照/hash 等关键采证错误会非零退出；两个修改文件都不在保护的 learner kernel / P2 reference 边界之内。
- **静态 Review PASS：允许 learner 在本地 A4000 运行 `bash runs/p3_c04_s05_performance/run_stage_a.sh n1024_preflight`。** 该阶段只验证 Index/Selection/Main 与参考正确性和 Flash GQA 正常路径，不验证 Graph/Cache 性能。N4096 仍须在 N1024 raw evidence Review 后运行。暂无 GPU/性能结果，不宣称 S05 或 Chapter Gate PASS。


### S05 · N1024 GPU Preflight 实际证据 Review（2026-11-13）

- Learner 已把 **两次真实 N1024 raw-run** 和 `runs/p3_c04_s05_performance/N1024_PREFLIGHT_EVIDENCE.md` 提交推送到 `learn/phase3`；两次执行代码 SHA 均为 `b30fd48f30cbce10e845814c209d8cbc502b5dba`。
- 首次 `stage_a_20261113_191907_n1024_preflight_VdeuTb`：`exit_code=139`（一般对应 SIGSEGV），`stdout_stderr.log` 为空，无结果 JSON，环境快照未体现持久显存增长。**根因未知**，不可认定 Kernel、CUDA、WSL 或代码某一步是元凶；不可丢弃此失败样本或把重试成功表述为稳定性已证明。
- 第二次 `stage_a_20261113_192641_n1024_preflight_0wmmD3`：`exit_code=0`，`preflight_status=PASS`；`correctness.json` 确认 Index vs frozen、Selection vs frozen (`selection_mismatch_rows=0`)、Sparse Main O/LSE vs full frozen gathered-sparse (rtol=atol=0.02)、Dense Flash GQA vs frozen Dense 均通过；Midx/O/LSE NaN=0。B1/N1024/Hq32/Hkv4/D64/Ksel8/block16，有效 token support density=0.2214634120464325。
- **Review 结论**：N1024 correctness/preflight **有效 PASS（一次成功运行）**，但存在一次尚未解释的早期 native `139` 异常，状态标注 `intermittent_crash_unresolved`，不宣称系统完全稳定。为符合 learner 最小成本原则，允许尝试**一次** N4096 Stage A：`bash runs/p3_c04_s05_performance/run_stage_a.sh n4096_stage_a`。先保障 GPU 无其他重负载、可用 VRAM；如 L2 属性读取不到，提供机器实际 `--l2-bytes`；若再次发生 139/native crash，应**停止盲目重试**，先收集进程退出阶段/core/dmesg 可得信息和日志，定位后才继续。S05 无性能证据，Graph/Cache 均待验证；Stage B 和 C04 Chapter Gate 仍 pending。


### S05 · Stage A 可观测性反馈（2026-11-13）

- Learner 反馈：N4096 Stage A 长流程中除了开头 RUN_DIR 和最终 PASS 几乎没有中间输出，不清楚实际执行阶段和剩余工作；希望明确测试耗时预算与可见进度。现有 N1024 第二次成功执行由环境 before/after 约 19:26:48–19:31:38，耗时约 4m50s，但主要含完整 frozen Gathered Sparse Reference，不能按 N² 外推 Stage A。
- N4096 默认 18 MeasureUnit × 3 rounds × 20 samples × 2 timers = 2160 条核心原始计时样本（不含 warmup/graph capture/Triton）。首次运行 **3–10 分钟只是粗略预估**，不构成稳定计时或性能结果；超过 15 分钟先检查进程和 GPU 而非直接判定卡死。
- 当前程序已经在 correctness 阶段结束时提前写入 results/correctness.json；summary.csv、manifest.json 接近结束才写。最小后续改良：增加 4 类无同步进度输出（正确性完成、Graph capture 完成、每轮 benchmark 完成、Triton cross-check 完成），Python 已 -u，打印 flush 即可。不增状态机、不改采样时序/正式 Event/Wall 时间窗口；本轮正在执行的 Python 进程不能通过修改源码追溯加打印，待下轮准备时处理。


### S05 · N4096 Stage A 原始性能测量 Review（2026-11-13）

- Learner-run `3ca58344` 已归档 N4096 Stage A 完整 raw run，执行代码 `c72ae33`，exit 0、2160 条样本、11 份 snapshot、Index/Selection/selected-row Main 正确性通过；CUDA Graph node/sentinel 检查通过。详见 [S05_STAGE_A_PERFORMANCE_REVIEW.md](S05_STAGE_A_PERFORMANCE_REVIEW.md)。
- GPT **从 raw_samples.csv 重新按 Round 统计**：Main Normal Hot GPU Event 中位 1520.64 / 887.74 / 751.62 µs；Dense 1324.53 / 1357.20 / 1346.56 µs；Joint 1279.38 / 1301.50 / 1299.81 µs。第一轮 GPU 状态 P5 / SM960 / MEM810，第二/三轮 P2 / SM1725/1695 / MEM6500。Main 频率/执行状态漂移很明显，Pooled Dense/Main 1.516× 不能当稳态结论；Dense/Joint 1.034× 仅薄弱描述性优势。
- Eviction Attempt 下 Main 更快于 pooled Hot，和 Dense 几乎没差异，不能判定严格 Cold/Hot 性能原因；Graph/Trition 结果同属描述性。Stage A 正确性和实验执行 PASS，但**性能稳态接受尚 pending**。
- Learner 最小成本原则：Stage B 暂不启动；仅在正式计时前加入一次全局 GPU 持续约 2–3 s warmup（不计时、不改 Kernel），保留既有分组 Hot/Eviction/Rotating，重新跑一次 N4096 并看三轮数据。若 Main 仍有大幅跨轮漂移或再次 native exit139，先定位，不盲目重跑；C04 Chapter Gate 未通过。


### S05 · GPU 全局预热最小 Patch 静态 Review（2026-11-13）

- Codex Local commit `f126e6d59d7f9a5e0baf1b7dff674de2b86f8ce2`（仅 `benchmark_stage_a.py` +23 行）已远端核对：在 collect_samples 之前，调用现有 Sparse Main 做 2.5 s 持续 GPU workload，每 32 launches CUDA synchronize 一次，末尾同步；不进入 Event/Host Wall/raw sample。不改变 C03/C04 kernel、frozen reference、Hot/Eviction/Rotating/Graph 样本语义。
- 在 correctness、graph capture、steady-state warmup、每个 benchmark round、Triton cross-check 结束后增加 `flush=True` 简单进度输出，均发生在正式 Event/Host Wall 时窗外。
- **静态 Review PASS，允许 learner 重新执行一次 `bash runs/p3_c04_s05_performance/run_stage_a.sh n4096_stage_a`**。预热 2.5 s 不等于频率稳定已证明；本次以 Main/Dense/Joint 三轮 latency 与 SM/MEM clocks 是否显著收敛为验收依据。S05 Stage B 和 C04 Gate 仍 pending。


### S05 · 10 秒 Prewarm 原始数据 Review（2026-11-13）

- learner 已将 10 秒 prewarm 的 N4096 Stage A 原始证据作为 commit `94a4c9126a8dc13675b7b25ff9632f03e513b523` 归档。执行源码 `b877be43`，exit=0、2160 条 raw samples、11 snapshot hash、Correctness、7 Graph sentinel/node 检查通过；prewarm 11310 launches。
- 三轮起始均为 P2、显存频率 6500 MHz；Main Normal Hot Event 793.408 / 876.544 / 741.376 µs，跨轮 max/min 1.182；Dense 1330.688 / 1339.872 / 1322.496，Joint 1294.336 / 1329.152 / 1305.984。10 秒不比 2.5 秒根本改善第二轮 Main 更慢的问题。Round 2 实施反序、Main normal hot 排最后；Round 1/3 正序排第一。测试顺序为可疑混杂因素，不证明直接因果。
- 更重要的新 raw 证据：Joint Single Graph Hot round2 前 15 个样本约 1.10 ms，第 16 个骤升 1.622 ms，后 4 个约 1.34 ms；Graph 也有单组内相变，不能笼统标记为稳定。
- **S05 Stage A correctness / evidence PASS，性能稳态仍 pending；暂不解锁 Stage B。** 下一步只建议执行**一次**固定组顺序（取消奇数轮反转）的 N4096 对照，保留其余测量条件，不再机械增加 10s 预热。完整审查见 [S05_STAGE_A_10S_PREWARM_REVIEW.md](S05_STAGE_A_10S_PREWARM_REVIEW.md)，需要 learner Review 后再决定 Gate/Stage B。


### S05 · N4096 固定顺序诊断 Review（2026-11-13）

- 远端 commit `f359117fa5b29484b5cd05ceaff4054be41b824a` 证明三轮 18 unit 顺序一致，10s prewarm 11305 launches、exit0，2160 raw samples、correctness/Graph checks PASS。原始数据分轮重算与诊断边界见 [S05_STAGE_A_FIXED_ORDER_REVIEW.md](S05_STAGE_A_FIXED_ORDER_REVIEW.md)。
- Main Normal Hot GPU Event `757.7/746.9/789.5 µs`，三轮 max/min 1.057（原反序 1.182）；Joint Normal `1269.7/1302.0/1296.4 µs`（max/min 1.025）。Main/Dense/Joint Single Graph Hot `866/883/858`、`1351/1376/1393`、`1300/1307/1326 µs`，分别 max/min 1.029/1.031/1.020。
- 尚存 Dense Normal 第1轮前16条约1.09–1.17ms，后4条约1.36–1.40ms 的**组内时延阶跃**，所以不能用全样本 pooled Normal 加速比声称严格稳态。Main 反序问题基本定位为顺序相关混杂而非仅预热不足，底层原因尚未证明。
- **Review**：Stage A 功能/正确性/实验采集及固定顺序诊断完成；停止盲目重跑。建议 learner 明确同意后准备 Stage B 的 N/Ksel 探索扫描，Single Graph 为优先对照，Normal 保留诊断，C04 Chapter Gate 仍 pending。运行时 benchmark dirty，manifest 记录旧 SHA；source snapshot 与最终代码仅差一个尾随空格，下次先提交代码再运行。附加的 `run_stage_a_and_push.sh` 不应自动作为已 Review 的运行入口。


### S05 · 一键执行/归档与 ABBA/BAAB 聚焦测量准备（2026-11-13）

- learner 要求未来只用本地一条 shell 命令完成实验、运行前/后 pull、自动归档 commit/push、仅提交本次 raw evidence；同时要求解释此前多次“测不干净”的原因并设计受控高可信对照，不能再盲目增加 prewarm。
- 在原有 `runs/p3_c04_s05_performance/run_stage_a_and_push.sh` 基础加固：默认 n4096_paired；运行前 pull、保护测量相关 dirty source，运行后 pull、单独 git commit --only 本次新 run dir、push+fetch 校验；允许 `.vscode` 与旧 S04 untracked 原状；GPU 失败保留证据并原码返回，不自动重试。Runner `run_stage_a.sh` 新增 n4096_paired 分发与 13 份源码 snapshot/hash（含 wrapper/new benchmark）。
- 新增 `benchmark_paired.py` 复用现有 C03/C04 Kernel、冻结 Reference、Flash SDPA、Graph Capture+sentinel：固定 N4096/Ksel8，先正确性验证，Main 10s GPU prewarm；只对 Dense/Full Joint **Single-Call Graph** 在 ABBA / BAAB 交替对象次序下做8 cycles×4 blocks×12 samples，每样本10次 Graph Replay 的 GPU Event 摊销平均；每块计时外独立 warmup，并逐 Cycle 记录 GPU 状态和配对 speedup。结果为 `paired_summary.json` + 完整 raw samples、manifest/Graph/correctness；**这是重复回放摊销吞吐口径而非单请求时延，也不是 Cold-L2 或等计算语义比较**。
- 新增 [ONE_CLICK_AND_PAIRED_PROTOCOL.md](../../../../runs/p3_c04_s05_performance/ONE_CLICK_AND_PAIRED_PROTOCOL.md) 详细说明用法与判据。源代码已提交至 Git，可供本地拉取和静态检查；**尚未在本地 A4000 执行/编译/验证**，不能提前宣称本新测试/Stage B/Chapter Gate PASS。默认入口：`bash runs/p3_c04_s05_performance/run_stage_a_and_push.sh`，首次运行前需从远端 pull 到本地。


### S05 · 默认测量协议改为三进程单对象基准（2026-11-13）

- Learner 再次明确指出：之前将多个对象、缓存状态、计时模式集中在同一 Python GPU 进程里，无法先建立干净的单对象基线；要求**先正确整理实验代码，再审计后续 Stage B/C 执行任务**。因此不再以 ABBA/BAAB 为默认入口，不再重复 Stage A 18-unit 混合测量。
- 新增 `benchmark_isolated.py` + `benchmark_isolated_suite.py`：固定 N4096/Ksel8，Main、Dense、Joint **顺序派生独立 Python 进程**；每个进程独立 CUDA context、Input/Graph、自己的 10s Graph prewarm、3轮×20条单对象 Hot CUDA Graph 样本。每个 Event 样本 10 次单逻辑调用 Graph replay 后摊销除10。Main 所需 C03 Metadata 生成、所有 Frozen/Spot 正确性检查均在正式预热与计时外。父进程不初始化 CUDA，不在任一测量进程间混放其他对象。
- 加固既有 `run_stage_a.sh`、`run_stage_a_and_push.sh`：默认 `n4096_isolated`，shell 内自动 bash -n/Python py_compile、运行前后 pull、测量源码 clean check、仅本轮 run dir 自动 git commit --only/push/fetch、错误码及 raw evidence 留存。明确允许现有 `.vscode` 和 S04 untracked 不被提交；ABBA 与旧 Stage A 仍可显式调用，但不自动执行。完整合同在 `runs/p3_c04_s05_performance/ISOLATED_BENCHMARK_PROTOCOL.md`。
- 审计了 [S05_STAGE_B_C_EXECUTION_AUDIT.md](S05_STAGE_B_C_EXECUTION_AUDIT.md)：Stage B 的 N1024/4096/8192×Ksel8/32 **尚未参数化实现，更未启动 GPU**；N8192 Index Midx=64MiB、262144 CTA，Selection BLOCK_NB=512，须先 GPU 资源/编译/少量正确性 Smoke；Stage C 为定向 TTGIR/PTX/NCU + learner-led 归因，不能跳过。
- 当前教学入口 [S05_ISOLATED_START_CARD.md](S05_ISOLATED_START_CARD.md)；**GPU 编译/执行未在本轮发生，所有新脚本仅已写入并推送 Git，性能 Gate/Stage B/Chapter Gate pending**。首次本地 learner-run 后先 Review 三进程的 raw evidence，不直接把跨进程 pooled median 比值宣称为稳态收益。


### S05 · 单配置参数化 Harness 重构（2026-11-13）

- Learner 决定撤销强制 B0-R 跨运行重复：首轮单对象独立进程测试使用自身预热、3轮×20样本评估本配置内部稳定性；可解释且正确则直接推进下一个 (N,Ksel) 配置。仅当异常、重要意外收益或小差异需严格证明时选择性重复，不自动重跑全部对象。
- `benchmark_isolated.py` 改为参数化 `--n {1024,4096,8192}` / `--k-sel {8,32}` / `--object {index,selection,main,joint,dense}`：所有对象统一 CUDA Graph Hot GPU Event 摊销口径、每对象独立 CUDA context 与自己的10秒预热；对 Index 选定 Query row 用独立有界 BlockMax Ref、Selection 在 N≤4096 全量 Frozen parity/N8192 独立抽查、Main O/LSE 9 rows、Dense causal GQA 9 rows；该次合法 selected Support Density 由实际 metadata 计算并归档。**不在任何单对象的 Event 内调用其他待测 Kernel。**
- `benchmark_isolated_suite.py` 每次只处理一个配置，显式 `--objects` 子集且每对象独立子进程，失败停止/保存原始状态，不自动跑下一配置、不自动做跨运行重复。N8192 先 `--smoke-only`（编译/正确性/Graph/资源记录、无计时），必须人工 Review 后再使用 `--acknowledge-large-n` 放行正式 GPU 采样。普通 N1024/4096 配置保持同一 Host 路径。
- 本地 `bash runs/p3_c04_s05_performance/run_stage_a_and_push.sh` 默认 `isolated --n 4096 --k-sel 8 --objects main,dense,joint`；源代码/CLI/快照/证据上传继续复用原来的安全 Runner（pre/post pull、源码 clean、静态检查、仅本轮 run commit/push）。历史 ABBA 和 18-unit Stage A 保留但不默认运行。新 Host 仅远端静态设计/合同审阅，**尚未在 A4000 实际编译/执行**。
- 详见 [ISOLATED_BENCHMARK_PROTOCOL.md](../../../../../runs/p3_c04_s05_performance/ISOLATED_BENCHMARK_PROTOCOL.md) 与 [S05_STAGE_B_C_EXECUTION_AUDIT.md](S05_STAGE_B_C_EXECUTION_AUDIT.md)。下一步 B0 一次 GPU 执行与原始数据 Review；Stage B 逐配置单次运行等待 B0 放行，Stage C/Chapter Gate 仍 pending。


### S05 · N4096/Ksel8 独立进程 B0 原始证据 Review（2026-11-13）

- 首次参数化 Harness 本地实跑已由 learner 自动提交至 `runs/p3_c04_s05_performance/stage_a_20261113_220228_isolated_9yzrZM/`；执行源码 `4b97fce92a6efd59b65911e4470532a904378508`。三个子进程 Main/Dense/Joint 全部 exit0，180 raw GPU Event 样本 + command/environment/source snapshot 完整归档；Correctness、Graph node/sentinel（1/1/3）均 PASS，Main/Joint `effective_support_density=0.0579692461`。
- 每对象10s 同对象 Graph Prewarm（Main 11392、Dense 7168、Joint 7296次），3轮×20条 Event 样本、每条10次 Graph Replay 摊销。Main 三轮中位 `875.059 / 862.106 / 853.811 µs`、Dense `1384.397 / 1377.536 / 1381.774 µs`、Joint `1346.538 / 1356.427 / 1370.931 µs`；round max/min 1.0249/1.0050/1.0181；所有轮起始 P2、Mem Clock6500MHz，SM Clock 仍变化。
- **可接受单对象探索性性能基线**，较旧18-unit混测清晰，不强制 B0-R 跨运行重复。但三个对象**每轮首样本系统性偏快**（例如 Main首轮704µs vs median875µs；Dense三轮首样本约1.14–1.19ms vs median1.38ms；Joint约1.12–1.15ms vs median1.35ms），原因未知，不可静默删除。Dense/Main=1.6003与Dense/Joint=1.0169仅为不同进程描述性值，不能宣布微小端到端加速确定成立。
- 本轮 Review 详见 [S05_B0_ISOLATED_REVIEW.md](S05_B0_ISOLATED_REVIEW.md)。下一轮建议明确只跑 **N1024/K8** 配置的 `--objects index,selection,main,joint,dense`；Stage B 尚未实跑，Chapter Gate 保持 pending。运行前 Git 中已 stage 的 S04 原始目录未被本次自动提交，`.vscode` 也未触碰。


### S05 · Stage B N1024/K8 五对象原始样本 Review（2026-11-13）

- learner 已运行 `bash runs/p3_c04_s05_performance/run_stage_a_and_push.sh --n 1024 --k-sel 8 --objects index,selection,main,joint,dense`，自动归档目录 `runs/p3_c04_s05_performance/stage_a_20261113_222720_isolated_EOSO5r/`。执行代码 `272c345`（明确 fetch+ff 修复已生效）；五个独立进程退出码0、各10s自身Graph预热、Correctness/Graph sentinel PASS，300条原始 GPU Event 样本完整。
- N1024/K8 的全部样本中位数：Index **24.339µs**、Selection **11.162µs**、Main **188.550µs**、Joint **229.069µs**、Dense **108.632µs**；有效稀疏 density=0.2214634。N1024 下 Joint 耗时约 Dense 的2.109倍，Main 自身就比 Dense 慢约1.736倍；与已测 N4096 的 Main862/Joint1356/Dense1379µs 对比，观察到短→长序列稀疏路径相对成本改善的趋势；不支持宣称严格数学等价或确定的1–2%长序列优势。
- **Timing caveat**：Index三轮20.17/24.34/25.09µs（max/min1.244），Joint205.00/244.74/244.79µs（1.194），Main177.66/193.64/193.74µs（1.091）。原始数据存在明显组内分段阶跃，不得宣称所有对象都已经稳态，亦不事后剔除样本。短序列大幅劣于Dense的结论幅度远大于波动，按learner原则保留探索性证据、无需机械重跑。
- 详细 Review：[S05_B1_N1024_K8_REVIEW.md](S05_B1_N1024_K8_REVIEW.md)。**下一次只补 N4096/K8 的 Index/Selection 两个独立进程**：`bash runs/p3_c04_s05_performance/run_stage_a_and_push.sh --n 4096 --k-sel 8 --objects index,selection`；已有 N4096/K8 Main/Dense/Joint B0证据不必强制重跑。之后分别测 N1024/N4096 K32；N8192 先 Smoke/Review。Chapter Gate pending。


### S05 · Stage B N4096/K8 Index/Selection 分段成本补全 Review（2026-11-13）

- Learner 一键提交 `runs/p3_c04_s05_performance/stage_a_20261113_223740_isolated_rfcHWj/`，执行源码 `89d3ba8`，`--n 4096 --k-sel 8 --objects index,selection`。两个独立 Python 子进程均 exit0，各10s自身 Graph预热，Correctness（Index Selected Rows、Selection 全16384行 Frozen parity）和单节点Graph sentinel PASS，120条原始 GPU Event 样本归档；源码快照与执行 commit 对齐。
- Index 三轮中位 `330.843 / 303.757 / 326.030 µs`，全60样本 `326.030 µs`，轮间 max/min 1.089，组内仍存在266–276→330–350µs阶跃及403/406µs峰值；Selection `122.840 / 125.440 / 126.874 µs`，全60中位 `125.429 µs`，轮间 max/min 1.033，个别167.6µs尖峰。只能做探索性成本比较，不可标为严格稳态。
- K8五对象 Scaling 信息齐备：N1024→4096（N×4），Index **24.339→326.030us (13.40×)**、Selection **11.162→125.429us (11.24×)**、Main188.550→861.901us(4.57×)、Joint229.069→1356.427us(5.92×)、Dense108.632→1379.328us(12.70×)。动态路由成本占比随N增加，但Dense增长更快，Joint由短序列明显慢于Dense到N4096近乎持平。中位数跨独立进程和不同轮次不得强行相加或证明小幅加速。
- Review细节：[S05_B2_N4096_K8_INDEX_SELECTION_REVIEW.md](S05_B2_N4096_K8_INDEX_SELECTION_REVIEW.md)。**下一步只跑 N1024/Ksel32 五独立对象**，然后N4096/Ksel32；按原原则无需强制重复K8。N8192须先Smoke，Stage C/Chapter Gate pending。


### S05 · Stage B N1024/K32 五对象原始数据 Review（2026-11-13）

- 本地一键运行 `--n 1024 --k-sel 32 --objects index,selection,main,joint,dense`，自动归档 `runs/p3_c04_s05_performance/stage_a_20261113_225207_isolated_VxSQhB/`；执行源码 `8aed1cc`。5个独立Python进程均exit0，Correctness（含Selection全4096行Frozen parity、Main O/LSE 9 row）、Graph node 1/1/1/3/1及sentinel PASS；每对象10s自身Graph预热、60条raw Event，合计300条。
- N1024/K32全部样本中位（µs）：Index **20.275**、Selection **15.667**、Main **618.035**、Joint **672.307**、Dense **105.574**；三轮中位max/min依次1.151/1.006/1.013/1.022/1.033。Index第三轮存在20→23–26µs plateau，Main/Joint的轮首数据系统性偏快但中位较稳定；保留波动与未知机制，不静默剔除。
- N1024 Ksel8→32 的 Main耗时188.550→618.035µs(3.278×)，Joint229.069→672.307µs(2.935×)，Selection11.162→15.667µs(1.404×)；有效causal支持密度**22.15%→74.24%**，K32在N1024下极不稀疏，Joint耗时约为Dense 6.368×。Index/Dense在不同独立运行中出现的小幅变快不可当作Ksel导致真实提速。
- 完整Review见 [S05_B3_N1024_K32_REVIEW.md](S05_B3_N1024_K32_REVIEW.md)。**下一轮只运行 N4096/Ksel32 五对象**，以后再进入N8192 Smoke。仍不强制跨运行重复，不自动放行Stage C或C04 Chapter Gate。


### S05 · Stage B N4096/K32 五对象原始证据 Review（2026-11-13）

- Learner 一键执行 `--n 4096 --k-sel 32 --objects index,selection,main,joint,dense`，本轮归档 `runs/p3_c04_s05_performance/stage_a_20261113_230137_isolated_hTyJQb/`；执行源码 `4ebb531`。五对象独立Python/CUDA进程exit0、10s自身Graph预热、Graph nodes1/1/1/3/1 + sentinel PASS、Index独立6row、Selection全16384行Frozen parity、Main和Dense9row正确性PASS；300 Event raw样本完整归档。
- N4096/K32全部样本中位 µs：Index327.614、Selection440.829、Main3053.347、Joint3903.219、Dense1435.074；三轮median max/min分别1.049/1.004/1.003/1.007/1.019。Index和Selection仍有短时组内阶跃、个别尖峰，保留原样，仅作探索性成本曲线。
- 与N4096/K8比较：Index≈1.005×、Selection≈3.515×、Main≈3.543×、Joint≈2.877×、Dense≈1.040×；有效支持密度5.80%→23.11%，K32时Joint耗时是Dense约2.720×，当前未优化K32配置不具备端到端性能优势。四组N1024/4096×Ksel8/32的五对象数据现已齐备。
- 详细 Review：[S05_B4_N4096_K32_REVIEW.md](S05_B4_N4096_K32_REVIEW.md)。**下一次只做N8192/Ksel8五对象 `--smoke-only`（正确性/编译/Graph/资源，不计时）**，review后learner明确ack才允许正式采样。K32的N8192需单独Smoke；Stage C/Chapter Gate尚未PASS。


### S05 · Stage B N8192/K8 Smoke-only 资源与正确性 Review（2026-11-13）

- learner 执行并自动推送 `runs/p3_c04_s05_performance/stage_a_20261113_230843_isolated_EiBYHg/`，实际运行Git `32763a3066c47134587540b88dafcfb9eb3c6abb`，命令 `--n 8192 --k-sel 8 --objects index,selection,main,joint,dense --smoke-only`。5个独立子进程及外层 exit0；所有Correctness（Index6rows、Selection全张量合同+6rows、Main/Joint9rows O/LSE、Dense9rows）/Graph Sentinel及node 1/1/1/3/1 PASS，命令、源码快照/sha和环境记录齐备。
- 每个子进程在Graph Capture后的PyTorch peak reserved：Index184MiB、Selection170MiB、Main186MiB、Joint186MiB、Dense286MiB；每次记录的GPU剩余可用显存约14.59–14.67GiB。无编译/OOM/原生崩溃；不把reserved误当整卡峰值，也不把独立进程显存求和。
- N8192/K8 `effective_support_density=0.02920175716`（2.92% causal denominator）；N8192的Selection不跑完整Frozen parity，仅全张量metadata invariants+selected row检查，因而本次仅有界Smoke正确性结论。**Smoke没有正式预热/性能样本，rounds=0、prewarm_seconds=0，不宣称N8192加速或稳定性**。
- 详见 [S05_B5_N8192_K8_SMOKE_REVIEW.md](S05_B5_N8192_K8_SMOKE_REVIEW.md)。**经Reviewer审查，放行且仅放行N8192/K8的单配置正式计时**，下一命令 `bash runs/p3_c04_s05_performance/run_stage_a_and_push.sh --n 8192 --k-sel 8 --objects index,selection,main,joint,dense --acknowledge-large-n`；K32的N8192须另行Smoke+Review。Stage C、S05/C04 Gate仍pending。


### S05 · Stage B N8192/K8 五对象正式GPU Benchmark Review（2026-11-13）

- 用户成功一键执行 `--n 8192 --k-sel 8 --objects index,selection,main,joint,dense --acknowledge-large-n` 并自动Push证据 `runs/p3_c04_s05_performance/stage_a_20261113_231843_isolated_zsMGin/`，运行时Git `9b53378`，仅新增本轮52份证据，主要Benchmark/Harness/learner C03C04源码快照均与该执行Commit完全一致。五独立进程均exit0，10s自身Graph预热、每对象3×20样本×每样本10 Graph replay；Correctness（N8192有限selected行与全metadata invariants）、Graph nodes 1/1/1/3/1、sentinel PASS，300条raw Event完整。
- **实测N8192/K8 Hot Graph amortized GPU Event all60 median**：Index **1344.717 µs**、Selection **550.704 µs**、Main **1839.309 µs**、Joint **3834.862 µs**、Dense Flash **5464.269 µs**；Dense/Joint **1.424893×**，完整Joint相对Dense的GPU时间降低 **29.82%**。真实支持密度2.920% causal，Main-only相对Dense约2.971×。**首次有明显完整动态稀疏性能优势，但非数学同支持集/模型质量证明，也非独立请求latency。**
- 三轮中位数波动的max/min Index1.0052、Selection1.0069、Main1.0088、Joint1.00155、Dense1.0109；全部60样本仍能看到Index首样本偏快、Joint个别首样本偏慢和Dense偶发尖峰，原样归档不滤。每轮GPU P2/mem6500但SM Clock未锁，故认定探索性Scaling而非正式稳态微差加速证明。
- N4096→8192（K8）N×2时Index成本×4.125、Selection×4.391、Main×2.134、Joint×2.827、Dense×3.962，验证当前Kernel计算结构中长序列Main优势抵过部分动态路由成本的趋势；Index+Selection独立中位数合计约1895µs与Main约1839µs同量级，二者不可强行相加当作Joint的严格分解。完整Review：[S05_B6_N8192_K8_BENCHMARK_REVIEW.md](S05_B6_N8192_K8_BENCHMARK_REVIEW.md)。
- **下一步只有N8192/K32 Smoke-only五对象**，审查Graph/编译/资源/Correctness后才显式放行正式计时；不重复K8、不修改Kernel、不提前开启Stage C或C04 Chapter Gate。


### S05 · Stage B N8192/K32 Smoke-only 手动归档 Review（2026-11-13）

- learner 执行N8192/K32五对象 `--smoke-only`，一键Runner先已完成第1/2/3步，Git第4步SSH连接到198.18.0.59:443中断，**Smoke未失败，仅未自动Push**；后手动恢复Git同步/本轮目录Commit与Push，远端新增唯一证据目录 `runs/p3_c04_s05_performance/stage_a_20261113_232714_isolated_n3REWA/`，运行Git `bcce238`，新增36文件全部属于该run，7个关键Host/Kernel源码快照与运行Git完全匹配。
- 五独立子进程、外层exit0，Index/Selection/Main/Joint/Dense有限Correctness与Graph nodes1/1/1/3/1、Sentinel均PASS。PyTorch peak reserved分别184/230/226/226/286MiB，Graph后GPU free约14.59–14.67GiB。N8192 Selection采用全张量metadata invariants+6 independent row，而非Frozen full parity；Main/Joint 9 row O/LSE，Dense 9 row。**本次无任何GPU Event性能样本**（manifest smoke-only true, rounds=0）。
- N8192/K32有效支持密度 `0.1193701923`（11.937%，K8为2.920%），Ksel预算4倍导致支持位置约4.09倍；尚不能判断K32实际速度。完整Review见 [S05_B7_N8192_K32_SMOKE_REVIEW.md](S05_B7_N8192_K32_SMOKE_REVIEW.md)。
- 审查后**放行下一轮N8192/K32五独立对象正式计时**：`bash runs/p3_c04_s05_performance/run_stage_a_and_push.sh --n 8192 --k-sel 32 --objects index,selection,main,joint,dense --acknowledge-large-n`，不加`--smoke-only`；如果再次在第4步Git SSH失败，手动恢复归档，不重新做GPU实验。Stage C/S05及C04 Gate pending。


### S05 · Stage B N8192/K32 正式Benchmark六配置收口 Review（2026-11-13）

- N8192/K32正式计时原始运行 `runs/p3_c04_s05_performance/stage_a_20261113_233716_isolated_2PWfcN/`，GPU执行SHA `c469bdc5`，五对象 Index/Selection/Main/Joint/Dense各独立CUDA进程exit0、自身10s预热、Graph nodes1/1/1/3/1 + sentinel、有限正确性全PASS；300条raw Event样本已Review。七份Host/learner Kernel源码快照与执行Git一致。
- 本次五对象Hot Graph Event all60中位(µs)：Index **1340.672**、Selection **1931.469**、Main **6609.753**、Joint **10078.259**、Dense **5480.243**；有效causal支持密度**11.937%**。Joint/Dense耗时比**1.839×**（Joint更慢），Main-only自身比Dense慢20.6%。三轮median max/min依次1.0085/1.0270/1.0102/1.0059/1.0050，带真实轮首瞬态与未锁频限定，但足以判断当前K32配置的巨大劣势。
- 与N8192/K8的Index1344.717/Selection550.704/Main1839.309/Joint3834.862/Dense5464.269µs相比较，K32/K8的Selection3.507×、Main3.594×、Joint2.628×，Index/Dense近似不变，支持密度2.920%→11.937%。K8的完整Joint相对Dense有1.425×描述性加速，而K32显著慢于Dense；不同支持集不证明同语义性能或模型效果。
- **Stage B原计划N1024/4096/8192×Ksel8/32六配置全部完成**，各配置均已运行、Review、归档；详见 [S05_B8_N8192_K32_BENCHMARK_REVIEW.md](S05_B8_N8192_K32_BENCHMARK_REVIEW.md)。下一步**不跑更多Scaling、不重复旧配置**，首先由learner和导师推导Dense/稀疏Main/完整Joint理论FLOPs上限并对比实测，再按课程合同启动Stage C代表性TTGIR/PTX/资源、必要时NCU根因分析。Stage C和S05/C04 Gate尚未关闭。本地S04 staged raw-run、`.vscode`仍独立。


### S05 · Stage B2 G0 Preflight 定向修复（2026-11-14）

- 以远端 `b96abb822766c9bf9ba46639d6eda2683322256e` 为基点，只修改 `b2_capture/` 与 C04 planning 文档；未修改 learner-owned Kernel、Frozen Reference、历史 raw run 或 `CURRENT_STATE.md`，未运行 GPU/JIT/NCU/NSYS/Benchmark。
- 修复 validator：非零退出码恒为采集 FAIL，完整现场单列 `evidence_preserved=true`；成功路径新增 compile/NCU/NSYS/timing 模式合同和 `file_exists/report_readable/target_identity_verified/key_metrics_verified` 四层结果。compile 索引空产物、报告缺失、损坏 SQLite 均 fail-closed。
- 修复 Driver/Shell：target exit 0 但 validation FAIL 时 Driver 返回1；实际 Shell 副本的 mock 证明 compile 通过、NCU validation模拟失败后不会进入 NSYS。G1 参数固定为 N1024/K8 Main、NCU basic 与固定 range，附加参数被拒绝。
- `cuda.bindings` 延迟到 NCU/NSYS Profiler API 路径；compile helper 在 import blocker 下通过。四个 Optional NCU variant 全部 `NOT_READY`，preflight 证明不能生成命令。
- CPU-only evidence：`py_compile` PASS；`bash -n` PASS；18项 unittest PASS；G0 preflight PASS（61 enabled plans、历史 timing 30/30、4 optional NOT_READY、GPU actions 0）；G1 dry-run固定生成3个计划；`git diff --check` PASS。真实报告身份与关键指标仍 `NOT_VERIFIED`，留待 learner 明确授权的 G1 回读。


### S05 · 六配置理论 FLOPs/Tile/Selection 代价审计（2026-11-13）

- 为回应Learner“六组配置理论计算量/理论加速比和剩余优化空间”需求，基于C03 Index/Selection、C04 Main真实源码、S05的完整六组Metadata原始整数统计，新增 [S05_THEORETICAL_WORK_AND_HEADROOM.md](S05_THEORETICAL_WORK_AND_HEADROOM.md)、[theory_cost_model.py](../../../../../runs/p3_c04_s05_performance/theory_cost_model.py)（纯Python stdlib、不用CUDA、从各run Manifest/summary/correctness核验）、[THEORY_COST_SIX_CASES.csv](../../../../../runs/p3_c04_s05_performance/THEORY_COST_SIX_CASES.csv)（六行完整29列数据）。
- 数学合同：B1/Hq32/Hkv4/G8/D64/Didx32/block_size16；1FMA=2FLOPs；Dense causal QK+PV `4×Hq×D×N(N+1)/2`，Main有效QK+PV `4×G×D×E`（E来源真实Hkv Metadata）；Index当前 `tl.dot` 对全N²计算后才因果mask，`F_index_full=2×Hkv×Didx×N²`；Main每selected block在含8个无效Head的16×16×64 Tile上做两次tl.dot，`F_main_tiled=65536×selected_block_loops`。Selection用K次Nb候选`tl.argmax`，不属于Tensor Core FLOPs，单列比较代理与CTA，不能把1/density当完整Joint理论加速。
- **N8192/K8**：Dense有效Dot274.911GF、Index全N² Dot17.180GF、Main有效Dot8.028GF、Main当前Tile Dot17.062GF，当前Index+Main名义Dot34.242GF；有效Main理想算术倍率34.24×，当前Joint名义Dot等吞吐率假设倍率8.03×，Joint实测GPU加速1.425×。Selection另有约131.86M ArgMax规约比较代理；不可以推断剩余精确6×可实现优化。
- **N8192/K32**：Dense274.911GF、Index17.180GF、Main有效32.816GF、Main当前Tile66.639GF，Joint名义Dot83.819GF；有效Main8.38×、名义Joint Dot3.28×、实测Joint仅0.544×（Joint耗时Dense的1.839×），Selection ArgMax比较代理约502.33M。Main-only已6.610ms>Dense5.480ms，即使去掉Index/Selection也不能凭当前Main获胜；全部Joint至少需要降低约45.6% GPU耗时方可达到当前Dense测量时间。
- 六配置逐行理论/实测已汇总报告和机器可读CSV，公式统计E的独立组合数与六份GPU Metadata整数值吻合；代码模型仍需Learner在新一轮课堂Review，Stage C保持ready_not_active，不进行未授权GPU/Kernel优化或自动关闭S05/C04 Gate。
### S05 · Stage B2 G1 GPU Smoke Review（2026-11-14）

- learner 在执行 commit `a458dea1737aebcf135bea6eedc707814e9dbefb` 上运行固定 `gpu-smoke --acknowledge-gpu-smoke`；生成 Compile、NCU basic、NSYS 三组 `N1024/K8/Main` raw evidence，三个子进程 exit0，validation PASS，且 correctness/metadata/input/source 身份跨运行一致。
- 已只读回放 validator，并直接读取 Compile IR/PTX/metadata、NCU CSV/details 与 NSYS SQLite：三模式的文件存在、报告可读、目标 Kernel/Graph 身份、G1 关键资源/时间线字段四层均 PASS。NCU 只有一个目标 Kernel data row；NSYS 记录同一单节点 Graph 的三次 replay。
- G1 结论为 **PASS / evidence ready for independent review**。NCU replay duration 不是正式 Benchmark latency；NSYS 是 software-instrumented Node trace；Optional NCU Joint Graph/Cache/Source-SASS 仍 `NOT_READY`。未运行额外 GPU/Profiler，未修改 raw evidence、Kernel、Reference 或 `CURRENT_STATE.md`，不自动启动 G2/G3。
- 完整审查：[S05_B2_G1_SMOKE_REVIEW.md](S05_B2_G1_SMOKE_REVIEW.md)。


### S05 · Stage B2 G2 CPU-only Preparation（2026-11-14）

- 以 G1 通过提交 `73bd24171a6001f3ce094fda152d73b4b8284a4e` 为基点，只修改 `b2_capture/` 与 C04 planning 文档；未运行 GPU、JIT、NCU/NSYS target、Graph Replay 或 Benchmark，未修改 learner-owned Kernel、Frozen Reference、历史 raw evidence 或 `CURRENT_STATE.md`。
- Timing validator 已与真实 suite Summary 对齐，并直接只读回归 N8192/K8 历史 Summary 的五对象 300 samples。NCU G2 使用本机 `--list-sections` 核实的八个定向 Section，不使用 `--set full`；固定六任务按单任务、排他锁、失败停止、报告大小、完整日志和实际 replay pass 合同生成独立命令。
- 新增 NSYS SQLite read-only → CSV/JSON 导出及验证，覆盖实际 Kernel 名、Graph/Node ID、start/end、Stream、NVTX Range 和 diagnostics，同时保留原生报告。Mock SQLite 与 G1 真实 SQLite 临时导出均通过，真实源 SQLite 的 SHA-256/mtime 不变。
- CPU-only evidence：26 项 unittest PASS；`py_compile`、`bash -n`、四份 JSON 解析、`git diff --check` PASS；G0 preflight PASS（61 enabled plans、历史 timing 30/30、24 个本机 NCU sections、六个 G2 plans、四项 Optional `NOT_READY`、GPU actions 0）。正式 G2 仍需单独授权，推荐首项 `main-n8192-k8`。
