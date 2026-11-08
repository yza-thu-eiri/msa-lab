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
