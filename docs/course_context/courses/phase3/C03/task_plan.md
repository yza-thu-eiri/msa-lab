# P3-C03 Task Plan

## 当前检查点
**S02：单一实验的接口与脚手架准备**（2026-11-05）。S01 的 producer/consumer、Midx 生命周期及两阶段 baseline 已在 GPT 与 learner 讨论收口；下一步由本地 Codex 核实实际接口和配置，准备 Host/fixture，核心 GPU Kernel 由 learner 在 S03 编写。**尚无 C03 Kernel、数值/性能运行或 Gate。**

**唯一执行交接**：[S02→S03 单实验交接](S02_S03_LOCAL_EXPERIMENT_HANDOFF.md)。不要把不同 shape/Tile 的自动测试当作多份 Kernel 或多套实验项目。

## 本章后续

1. [complete: design only] S01：数学合同、Index/BlockMax/Selection 的 producer/consumer、显式 Midx 边界、CTA 输出所有权已完成架构讨论；不是性能最优性证明。
2. [in progress] S02：Codex 核对 A4000/SM86 + Triton 真实 API/dtype/layout、一个 Program 对应的 Q/Key Block 与 Midx 地址、准备**一个 Kernel TODO + 一个 Host 实验入口**，完成后停止让 learner 接手。
3. [pending] S03：learner-owned Triton GPU Index BlockMax，P2-C01 parity 与边界 case（同一程序多输入）。
4. [pending] S04：冻结 Selection consumer 对接，ties/local/canonical metadata parity。
5. [pending] S05：先测完整 Index→Selection 路径，再受控改变少量 Tile/warps；原始证据归档、Review、Gate。

约束：不编辑 P1/P2 frozen References，不抢跑 C04/C05/C06，未经明确授权不代替 learner 运行 GPU，不默认 commit/push learner work。不预先实现多种 kernel 后端或生产级调度。
