# P3-C05 · Execution Plan

## S00 · 已确认备课（2026-11-19）

本章目标、五个建议 Study Units、两个自然 Milestone 与 Gate 验收范围已获 learner 确认。本条记录 S00 历史备课；教学推进与独立续学入口见 [S01_START_CARD](S01_START_CARD.md)，完整合同见 [TASK](TASK.md)。动态状态只由 CURRENT_STATE 维护。

- Milestone A：S01 控制边界与自主设计 → S02 learner 实现与 Oracle → S03 复用与资源/性能对照。
- Milestone B：S04 真实结构优化自主设计、实现 → S05 编译/性能证据及设计取舍；若 A 已满足同等实质目标，复用证据，不人为重复。
- Chapter Gate：按 TASK G01–G07 确定覆盖范围，临近收口再形成可执行的验收任务并确认。归档 Chapter Review/Handoff，下一章 C06。
- 依赖：C04 已冻结，C05 不重开 C04。F01/F06 等旧机制在自然消费者处恢复，不重新全量考试。
- S01 教学采用 Start Card 的知识增量与因果推进，先讲主动控制手段、再进入独立设计；实际设计后才确认实现边界、代码位置和实验安排。不重复已经讲过的机制，不预填目标方案，不设置固定时间预算。2026-11-19 learner 反馈启动提示未有效引导学习，已按此修订教案；不据此标记任何学习阶段完成。

发现新的研究候选时写入 findings 或既有研究账本，按消费者延后。任何进度更新依据实际证据，未执行不标完成。


## 2026-11-22 · S01 教学路线修订

- 依据 learner 对前几轮“普通 Triton 间接影响”教学的反馈，停止把源码位置/参数调节包装成物理控制的替代品。
- 重新区分：Triton 表达任务 ownership、Grid/CTA、逻辑 Shape/Tile 和算法依赖；Gluon 3.6.0 在需要显式布局/Shared Memory/MMA Operand/Ampere async copy 时直接表达；CUDA/CuTe 只在需求超出 Gluon 能力时考虑。
- 以 `uv.lock` 中 Triton 3.6.0 与 A4000/SM86 为版本/硬件边界。S01 仍只做机制学习、已有证据阅读和纸面设计；不修改目标 Kernel、不运行 GPU、不启动 S02。
- 新教学顺序：A 任务/CTA Ownership；B Gluon 显式 Thread/Warp Layout 与 MMA Operand；C Operand 生命周期与异步数据移动；D 抽象选择与复用成本。保留 learner-led GQA 设计，不预设其架构答案。


## 2026-11-23 · S01 收口转 S02

- S01 机制教学、已有证据与设计候选收于 [S01 Review](S01_REVIEW.md)；未验证的 Gluon 编译能力、Q Loop Load 实际消除及 GQA matched lower-reuse 对照不能记为完成。
- S02 新入口：[S02 Start Card](S02_START_CARD.md)。按 learner 选择先完成完整 Gluon Sparse Main 正确性，再建立同一 Gluon 路径中 Q Fragment 循环内/外双变体，最后补齐 GQA CTA 复用对照的实施。具体代码组织、Tile/布局和核心实现归 learner 主导；导师不预写。
- S02 收口后再按实际 evidence 进入 S03 复用性能调查。Stall/同步结构候选保留到后面的优化调查，不抢占本轮学习。
