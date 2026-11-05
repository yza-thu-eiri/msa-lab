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
