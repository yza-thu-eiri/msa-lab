# P3-C03 Task Plan

## S03 正确性收口任务（已完成，2026-11-08）

1. [完成] 补齐 Host 的 `block_size` / `block_k` 最小合同，保留 learner-owned Kernel 算法。
2. [完成] 同一 Kernel 和 Host 通过 `--block-k` 运行主场景 64，raw run `20261108_102916` exit 0、mismatch 0。
3. [完成] 同步动态状态、计划和进度；静态语法、diff 与冻结 Reference 检查见本轮交付。

## 当前检查点（已关闭）
**2026-11-10 C03 Gate PASS**。learner 已完成 A01/A02/B01/C01/D01 综合复盘，决定保留当前 baseline，不继续精细调优；完整结论见 [HANDOFF](HANDOFF.md)。S03/S04 correctness 与 S05 benchmark/profiler raw evidence 已归档。下方 S02/S04/S05 内容是执行时的历史计划与 Review 快照，历史「Gate pending」不代表当前状态。

历史脚手架交接：[S02→S03 单实验交接](S02_S03_LOCAL_EXPERIMENT_HANDOFF.md)；其中 R=1 和 Grid 设想已由 [findings](findings.md) 的实际设计取代。不同 shape/Tile 仍使用同一 Kernel。

## 本章后续

1. [complete: design only] S01：数学合同、Index/BlockMax/Selection 的 producer/consumer、显式 Midx 边界、CTA 输出所有权已完成架构讨论；不是性能最优性证明。
2. [complete: scaffold only] S02：Codex 已核对 A4000/SM86 + Triton 真实 API/dtype/layout、一个 Program 对应的 Q/Key Block 与 Midx 地址，并准备**一个 Kernel TODO + 一个 Host 实验入口**；只有静态语法/CLI 检查，无 C03 GPU 运行。
3. [complete: correctness] S03：learner-owned Triton GPU Index BlockMax，P2-C01 parity、边界 case 及主场景两种 Key Tile；见 [progress](progress.md)。
4. [complete: correctness review] S04：冻结 Selection consumer 对接，ties/local/canonical metadata parity 与 S03→S04 联合路径已验证。
5. [complete: engineering evidence and Gate] S05：完整 Index→Selection 路径、受控 Tile/warp 对照、原始证据归档与 learner Gate 复盘均已完成。

约束：不编辑 P1/P2 frozen References，不抢跑 C04/C05/C06，未经明确授权不代替 learner 运行 GPU，不默认 commit/push learner work。不预先实现多种 kernel 后端或生产级调度。

## S02 本轮执行计划

1. [complete] 核对分支/动态状态、冻结 Reference 签名、C02 raw-run 组织、本机 torch/Triton/SM86 与 `tl.dot` dtype/shape 边界；未编译或运行 C03 Kernel。
2. [complete] 在 `runs/p3_c03_index_blockmax_learner/` 准备单一 Python 实验入口与薄 raw-run wrapper；核心 Q/K 地址、Score、causal mask、BlockMax 和写回全部保留 learner TODO。
3. [complete] `py_compile`、`bash -n`、Host `--help`、`git diff --check` 与冻结 Reference diff 核对通过；未触发 Triton compile/CUDA，GPU correctness、benchmark、Profiler 均交还 learner。

## S04 独立 Review（2026-11-08，Review 分支）

本次授权以 `runs/p3_c03_selection_learner/S04_CODEX_REVIEW_HANDOFF.md` 为准，
在独立 worktree 的 `review/p3-c03-s04-selection-20261108` 执行，不切换学习分支。

1. [完成] 检查原目录未提交改动、读取 handoff、从远端 Review HEAD 创建独立 checkout。
2. [完成] 静态审查冻结 Oracle 与 M1–M6；复用原有 .venv，不安装环境。
3. [完成] 指定顺序六轮 A4000 运行全部 exit0/mismatch_rows=0；无需 Kernel 修复。
4. [完成] S03→S04 两个 case 均精确通过；额外非连续 stride/保护区通过；跨 producer 10/4096 行选择变化已保留完整分数。
5. [完成] Review/阶段总结、冻结边界和所有 raw run 完整性检查已完成。

本轮结果按用户要求提交推送同一 Review 分支；提交号与远端核验以 Git history 和最终交付为准。

不关闭 C03，不运行 S05 benchmark/profile，不更改 S03 或冻结 P2。

## S05 独立性能 Review（2026-11-10，已完成）

工作分支：`review/p3-c03-s05-performance`，起点为已验证的 S04 Review
`66e0c15d70b343c518b395133da6ecc7bb65a033`。原 `learn/phase3` 工作区保留未提交
learner 修改，只读核对，不 reset/stash/覆盖。

1. [完成] 环境、分支、冻结边界、S04 Review 与 C02 S05 NCU 工作流核对。
2. [完成] 建立 Benchmark/Profiler 计划和只调用既有 S03/S04 Kernel 的测量脚手架。
3. [完成] 三组 case correctness、50 个交错 Event 样本与 30 个 Host wall 样本；前三轮
   测量失败完整保留，第四轮作为正式受控对照。
4. [完成] Index BK64/128 与 Selection 4/8-Warp 定向 NCU，四配置采集/导出均 exit 0。
5. [完成] 成本账本、Profiler 结论、阶段 Review 与可复算 JSON；未修改 Kernel/Oracle。
6. [完成] 最终静态/冻结 diff/证据完整性检查；提交推送与远端 SHA 由 Git history 和最终交付记录。

S05 工程证据满足章节合同；C03 Gate 仍待 learner 复核与明确确认，本 Review 不关闭章节。
