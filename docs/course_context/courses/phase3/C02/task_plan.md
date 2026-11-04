# P3-C02 S04 正确性收口与 S05 交接计划

## 目标

以 learner-owned Dense FA2 Forward 源码和现有 raw run 为准，正式收口 S04 correctness；把编码过程中的机制、Tensor/shape、精度、API 与教学脚手架问题分层记录；将唯一动态状态推进到 S05 开始之前。不得运行新的 GPU 实验、修改 learner-owned Kernel、提前分析性能、宣布 C02 Gate 完成或 commit/push。

## 当前阶段

S04 源码、原始运行证据和学习过程已完成审计；课程状态、Learner Notes 与 chapter-local planning 已同步并通过静态一致性检查。当前停在 S05 evidence contract 设计之前，等待 learner 开始下一轮。

## 阶段

1. [complete] 检查 `learn/phase3`、工作区、AGENTS、CURRENT_STATE、COACHING_PROTOCOL、C02 TASK、Learner Notes 与已有 planning；识别并保留所有既有改动。
2. [complete] 审计 learner-owned Dense FA2 Forward、三组 S04 raw run、stdout/stderr、退出码和数值结果；不重跑 GPU。
3. [complete] 更新 Learner Notes、TASK、CURRENT_STATE、findings/progress，区分已证事实、编码问题归因和未验证边界。
4. [complete] 对文档状态、raw-run 路径、冻结边界和 diff 做静态一致性检查。
5. [complete] 交接 S05 的准确学习入口；停止，不启动 S05、不 commit/push。

## 关键边界

- S01–S03 已完成且原始证据只读，不重复运行或改写。
- S04 只按现有 correctness evidence 收口；S05 编译、资源和性能证据尚未开始。
- learner-owned Kernel 保持原样；本轮只整理材料与动态状态。
- 不运行 GPU、benchmark、Profiler，不生成新的编译产物。
- 已含 learner 编辑的 `online_lse_kernel` 原样保留，不删除、重写或冒充已验证实现。
- `CURRENT_STATE.md` 是唯一动态状态真源；chapter planning 保存本次决策与执行轨迹。
- 未经本轮额外授权，不 commit/push。

## 决策记录

| 决策 | 理由 |
|---|---|
| S04 correctness 可收口 | 基线、5 形状回归和 late-max 重标定 fixture 均有原始日志、exit 0、O/LSE 与独立 Reference 对齐。 |
| 不把 S04 通过外推为 S05/Gate | 当前没有 S04 的真实 TTGIR/PTX、资源信息、GPU timing 或受控 tile/warp 对比。 |
| 编码问题按层记录 | stride/shape/broadcast/online 公式属于需要保持的机制链；Triton 语法、命名摩擦和 Host 打印不冒充算法失败。 |
| S05 从“证据设计”开始 | 下一步先确定 baseline 编译/计时捕获合同，再由 learner 运行；本轮不实际采集。 |

## 错误记录

| 错误 | 尝试 | 处理 |
|---|---:|---|
| `CURRENT_STATE` 仍称 S03 未 commit/push | 1 | 以已推送提交 `d50235a` 和干净同步工作区为准，本轮文档中修正，不重做 S03。 |
| 同一 `apply_patch` 同时 delete/add planning 路径被拒绝 | 1 | 未产生文件改动；改用单次 `Update File` 整段更新。 |
| Codex 添加 late-max Host fixture 时写出无效 f-string 表达式 | 1 | `py_compile` 捕获，改为先计算概率质量 Tensor 再格式化；这是 Codex/Host 错误，不归因 learner，也未进入 GPU raw run。 |
