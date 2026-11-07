# P3-C03 Task Plan

## 当前检查点
**S03：learner-owned Kernel 实现待开始**（2026-11-05）。S02 已核实真实接口/环境并准备一个 Host、一个 Kernel TODO 与 raw-run 薄 wrapper；核心 Q/K 地址、Score、causal mask、BlockMax reduction 和写回由 learner 实现。**尚无 C03 Triton compile、GPU correctness、benchmark、profiler 或 Gate。**

**唯一执行交接**：[S02→S03 单实验交接](S02_S03_LOCAL_EXPERIMENT_HANDOFF.md)。不要把不同 shape/Tile 的自动测试当作多份 Kernel 或多套实验项目。

## 本章后续

1. [complete: design only] S01：数学合同、Index/BlockMax/Selection 的 producer/consumer、显式 Midx 边界、CTA 输出所有权已完成架构讨论；不是性能最优性证明。
2. [complete: scaffold only] S02：Codex 已核对 A4000/SM86 + Triton 真实 API/dtype/layout、一个 Program 对应的 Q/Key Block 与 Midx 地址，并准备**一个 Kernel TODO + 一个 Host 实验入口**；只有静态语法/CLI 检查，无 C03 GPU 运行。
3. [next: learner] S03：learner-owned Triton GPU Index BlockMax，P2-C01 parity 与边界 case（同一程序多输入）。
4. [pending] S04：冻结 Selection consumer 对接，ties/local/canonical metadata parity。
5. [pending] S05：先测完整 Index→Selection 路径，再受控改变少量 Tile/warps；原始证据归档、Review、Gate。

约束：不编辑 P1/P2 frozen References，不抢跑 C04/C05/C06，未经明确授权不代替 learner 运行 GPU，不默认 commit/push learner work。不预先实现多种 kernel 后端或生产级调度。

## S02 本轮执行计划

1. [complete] 核对分支/动态状态、冻结 Reference 签名、C02 raw-run 组织、本机 torch/Triton/SM86 与 `tl.dot` dtype/shape 边界；未编译或运行 C03 Kernel。
2. [complete] 在 `runs/p3_c03_index_blockmax_learner/` 准备单一 Python 实验入口与薄 raw-run wrapper；核心 Q/K 地址、Score、causal mask、BlockMax 和写回全部保留 learner TODO。
3. [complete] `py_compile`、`bash -n`、Host `--help`、`git diff --check` 与冻结 Reference diff 核对通过；未触发 Triton compile/CUDA，GPU correctness、benchmark、Profiler 均交还 learner。
