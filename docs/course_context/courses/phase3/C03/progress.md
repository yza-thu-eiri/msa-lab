# P3-C03 Progress

## 2026-11-05 · Chapter 启动（仅文档）

- P3-C02 Gate 由 learner 在综合复习后确认通过；S01–S05 原始证据已归档。
- 检查 `learn/phase3` 当前远端状态并读取 P2 Index/Selection 冻结合同。
- 创建当前 TASK 与 chapter-local planning；只激活 S01 架构设计。
- 未运行 C03 GPU/测试；未修改 C02 Kernel、P1/P2 Reference 或任何原始 runs。

## 2026-11-05 · S01 设计讨论收口，转 S02 脚手架准备（仅文档）

- learner 明确决定先使用独立 `Index Score + causal BlockMax → Midx → frozen Selection` 的可验证基线；完整 Token Score 不进 HBM，Midx 仍需全位置已定义（future-only 为 `-inf`）。
- 已讨论 CTA 所有权、causal skip 与 Warp divergence 的区别、CTA 内 Tile 与数学 Block 的关系；选用一个 CTA 拥有 Query Tile × 完整数学 Key Block，第一版 R=1。
- 放弃四个独立实验项目和预先穷举 MMA/Tile；确定**一个参数化 learner-owned Kernel、一个 Host、一个主场景、少量自动边界输入**。
- 真实代码/跑分未启动；本次只新增 [S02→S03 单实验交接](S02_S03_LOCAL_EXPERIMENT_HANDOFF.md)，并同步动态状态与 planning。下一步 Codex 只做 S02 interface+scaffold，无 GPU 运行。

## 2026-11-05 · S02 单实验脚手架完成，交还 learner

- 本地 `learn/phase3` 起初比远端落后一个 C03 激活提交；只读核对后 fast-forward 到 `1932f3e`。既存 `.vscode` 修改与备份文件未触碰。
- 核对本机 Python 3.12.13、torch 2.11.0+cu128、Triton 3.6.0、CUDA runtime 12.8、RTX A4000 / SM86、driver 572.16；只读取设备属性，未运行 C03 Kernel。
- 新增 `runs/p3_c03_index_blockmax_learner/index_blockmax_experiment.py`：唯一 Kernel 真源、固定 seed Host、主场景和两个边界输入、FP32 Midx 分配、P2-C01 differential check、误差/样本打印、S04 Selection consumer 接口。核心地址/Score/mask/reduction/store 保留五个 learner TODO，并以 `tl.static_assert(False, ...)` 阻止未完成实现产生假输出。
- 新增 `runs/p3_c03_index_blockmax_learner/run_experiment.sh`：每次创建不覆盖的时间戳目录，保存 command、environment、nvidia-smi、完整 stdout/stderr 与 exit code。
- `py_compile`、`bash -n`、Host `--help`、`git diff --check` 均 exit 0；冻结 P1/P2 Reference diff 为空。未触发 Triton compile、CUDA correctness、benchmark 或 profiler，未 commit/push。
- 下一步由 learner 从 Kernel 的 TODO 1 开始写二维 Q/K 地址与三类 index/mask；完成五个 TODO 并删除编译期断言后，先运行 `run_experiment.sh --case early_future_partial`。

## 2026-11-07–08 · S03 Index BlockMax correctness

- learner 实现 Q/K 地址和加载、Score、causal mask、按数学 Block 归约；Codex 在 learner 明确请求下辅助写回坐标与 store mask。实现和原有三次 raw run 已由 `f7480c6` 提交并推送。
- Grid 为 `(ceil(N/BLOCK_M), ceil(N/BLOCK_K), B*Hkv)`。主场景 `BLOCK_K=128, block_size=64` 时，一个 Program 将两个数学 Block 分别求 max 并写两个独立 Midx 列。
- learner 运行 `20261107_200420`（early_future_partial）和 `20261108_101050`（main，`BLOCK_K=128`）；Codex 经授权代跑 `20261108_101240`（query_tail_last_block）。三次 exit 0、mismatch 0，最大有限绝对误差分别为 `0.00027961`、`0.00081182`、`0.00056261`。
- 本轮按 learner 明确授权补充 Host 参数合同和 `--block-k`，并运行 [20261108_102916](../../../../../runs/p3_c03_index_blockmax_learner/20261108_102916/stdout_stderr.log)：主场景 `BLOCK_K=64`，Grid `(64,16,4)`，Midx `[1,1024,4,16]`，exit 0、mismatch 0、最大有限绝对误差 `0.00081182`；NaN 断言通过。
- 对照是 FP16 Reference 转 FP32 与 FP32 候选，容差为 `rtol=atol=2e-2`；结果不代表 bitwise parity。S04 Selection 集成未开始；S05 benchmark、Profiler 和完整 C03 Gate 未完成。

## 2026-11-08 · S04 独立 Review 开始

- 用户授权本轮 A4000 正确性代跑、最小修复、提交推送 Review 分支。远端 handoff 先于本地代码作为本轮范围依据。
- 原工作区有未提交 learner 与 .vscode 改动，保持原样；创建独立 managed worktree，Review 起点 c542a8df7da8223cb324f14fb69299e8efa41c2f。
- worktree 没有独立 .venv，使用原有已存在环境的符号链接；PYTHONPATH 指向 Review/src，不安装依赖。
- 本分支未提供 raw-run wrapper，新增薄 wrapper 保存环境、命令、源码快照、stdout/stderr 与退出码；fast_only 已发起，结果尚待观察。

## 2026-11-08 · S04 独立 Review 实际证据与总结

- A4000/SM86、Python3.12.13、torch2.11.0+cu128、Triton3.6.0。按 handoff 顺序 fast_only→tail→tie→small_margin→main→all，六轮 exit0、每个 mismatch_rows=0；S03 source=index 的 main/fast_only 两轮同样 exit0/mismatch0。原五个 case 和 block_m=16 未改。
- raw runs 为 20261108_201714_WOT1ZL、201916_8LYDgQ、201919_s2jPQj、201921_787Xsb、201924_BzKnzo、201926_3Oo4MZ、201944_FkQl8z、201946_LJyHQZ，均在 runs/p3_c03_selection_learner 下完整保存。首次编译出现非阻塞 _POSIX_C_SOURCE 重定义 warning，原样保留。
- review_diagnostics_20261108 复用原 Kernel：四轴非连续 Midx、IDs/count 非连续输出及视图外保护区通过，mismatch0、输入 backing 未修改。
- 同一 seed20261108 主场景 Q/K，S03 FP32 与 P2 FP16 Index 分数最大有限差0.0007759332656860352，跨 producer 10/4096行选块不同；每份 Midx 单独与冻结 Selection 精确对照均 mismatch0。所有变化行分数/ID 已打印保存，不修改 dtype/容差/Oracle。
- Selection 源文件相对 Review 基线 c542a8d 零修改，未重写核心算法，M1–M6/轴注释保留；S03和冻结References diff为空。新增 raw wrapper、定向诊断与 S04_LOCAL_CODEX_REVIEW.md，核心无需 corrective patch。
- 本轮是助手经授权代跑和独立 review，不证明 learner 已无提示掌握；阶段总结记录 Q/K/S、广播/归约/逐轮状态的真实学习短板。S05测量与C03 Gate仍未执行，等待 learner 复核明确SHA。

## 2026-11-10 · S05 独立性能 Review 启动

- 原学习工作区确认仍为 `learn/phase3@f41d623`，有 C03 planning、CURRENT_STATE、VS Code
  配置与 runs 的未提交 learner 修改；未写入、切换、stash 或 reset。
- 从 `66e0c15d70b343c518b395133da6ecc7bb65a033` 创建独立 managed worktree 与
  `review/p3-c03-s05-performance` 分支。复用现有 `.venv`，未安装依赖。
- 环境预检：RTX A4000 / SM86 / 16,376 MiB，driver 查询 572.16；Python 3.12.13、
  torch 2.11.0+cu128、CUDA runtime 12.8、Triton 3.6.0、NCU 2025.1.1。系统无 `nvcc`；
  当前 Triton JIT 与 NCU 路径不依赖单独 nvcc，仍在报告保留该边界。
- 已新增 S05 Benchmark 计划和 Host 测量脚手架；只 import/launch 既有 S03/S04 Kernel，
  尚未取得新的正确性、计时或 NCU 结果。

## 2026-11-10 · S05 第一轮计时诊断（保留但不作为正式 latency）

- raw run `20261110_114706_HeHI2c` 的三组 correctness 全部通过：两种 Index Tile 均在既有
  容差内，Selection 4/8-Warp 在同一 Midx 上均与 Oracle 精确一致。
- 第一轮每个 Event 只包含一次 launch；样本在当前 WSL/A4000 路径出现明显量化、分簇和
  与 Host wall 不可能同时成立的中位数，例如 fast-only Index Event 109.568 us，而包含 Host
  分配与同步的 API wall 中位数仅 54.404 us。该结果判定为测量分辨率失败，原始日志保留。
- 主场景 CUDA Graph 每 replay 含 20 个节点的交叉验证稳定为 Index 14.029 us、Selection
  2.970 us、Joint 17.459 us，说明可通过批量 Event 提高可测性。正式 Event 改为每个 raw
  sample 含 20 次**正常 launch**后取单次平均；不是 Graph，也不删除第一轮失败证据。

## 2026-11-10 · S05 第二轮计时诊断

- raw run `20261110_114843_9Diopg` 使用每 sample 20 次正常 launch；主场景结果已收敛，
  `BLOCK_K=64/128` Index 中位数为 24.006/20.685 us，Selection 4-Warp 为 15.404 us，
  Joint 128 为 30.307 us。
- fast-only 的首个 `BLOCK_K=64` 仍在采样期间从高延迟状态转入低延迟状态，P10/Median/P90
  为 121.549/148.557/188.959 us，后续同形状路径降到约 15–31 us；N=2048 的 BK64 也有
  较弱分段。该轮说明“批量 Event”解决分辨率但未完全解决计时前设备状态稳定问题。
- 正式轮把每个 Triton 对象的同对象 warmup 提高到 1000 次，P2/Host warmup 同步增加。
  第二轮保留为设备状态诊断，不挑选其中局部低值替代完整分布。

## 2026-11-10 · S05 第三轮计时诊断

- raw run `20261110_115009_IFw7IG` 对每个对象先做 1000 次 warmup，但 fast-only 与 N=2048
  的 Event 仍出现多个时间平台，且不同对象的平台切换时刻不同；仅增加顺序 warmup 不能保证
  受控 Tile/Warp 对比。
- 原因边界：实际观测到的是采集期间设备/WSL 计时状态漂移；尚无 GPU 指标证明唯一原因是
  DVFS、温度或 WSL Event 实现。不能从不稳定分布挑一个最低平台当正式结果。
- 正式设计改为六个 Triton 对象轮流采样、每轮旋转首个对象；每个 Event raw sample 覆盖
  200 次正常 launch 的平均值。这样比较对象在相近时间窗口经历相近外部状态，同时保持
  CUDA Graph 与正常 launch 口径分离。P2 已稳定，继续每 sample 20 次 callable。

## 2026-11-10 · S05 正式 Benchmark 与 NCU 完成

- 正式 Benchmark `20261110_115137_bxfT0t` exit0。fast/main/N2048 的两种 Index Tile 均
  correctness 通过；Selection 4/8-Warp 在同一 Midx 上均 exact。每对象保留50个Event raw
  samples，Host API各30个wall samples，主场景另有Graph交叉验证。
- 主场景 BK128 Index/Selection4/Joint 中位数16.990/15.578/31.458us；N=2048为
  58.324/15.891/69.701us。P2 callable stream主场景451.249us，Host wall545.567us，
  已明确不同口径。
- 定向 NCU `ncu_20261110_115241_9mdSIj` 的 BK64/BK128/Selection4/Selection8 四配置
  profiling、raw export、details export均exit0；完整 `.ncu-rep` 与命令保留。
- BK128 Grid减半、物理指令少30.6%，以更高shared换取Event/NCU收益；Selection8 occupancy
  更高但指令近翻倍、NCU duration更长。没有调整现有Kernel配置或源码。
- 新增 Benchmark计划、成本账本、Profiler结论、Local Review、测量/Profiler脚本与
  可复算 `S05_DERIVED_SUMMARY.json`。下一步只做最终静态/冻结检查、提交推送与远端SHA核验。
- S05工程证据可进入Gate讨论；learner机制复核与明确Gate确认尚未发生，不关闭C03。

## 2026-11-10 · C03 Gate 通过与版本收口

- learner 在会话中完成 A01/A02/B01/C01/D01 Review：明确 future-only Midx 必须写 `-inf`；禁止跨 CTA 普通 store 覆盖 partial max；分析 BK64/128 是资源与并行的复合效应；区分 Normal Event/Graph/NCU replay；明确停止本章精细调优。
- **Gate PASS 是本章学习验收，不是生产性能最优性声明**。现阶段保留 Index BK128 + Selection 4W；future-only CTA 裁剪、Selection Warp 布局、Midx 融合和更大 N 的专项实验延期。
- 收口入口为 [HANDOFF](HANDOFF.md)。课程状态同步至 `CURRENT_STATE.md`；旧报告中的「Gate 待复核」保留作历史执行快照，不再表示当前状态。
- 版本整合：此前 S04/S05 和两轮正式复测位于独立 Review/Experiment 分支；本次收口通过 GitHub PR 合并回 `learn/phase3`（最终合并 SHA 以 PR 为准）。不改 Kernel、Reference 或原始运行结果；仅删除内容与 `S05_DERIVED_SUMMARY.json` 完全相同的派生 `.stdout` 副本。
