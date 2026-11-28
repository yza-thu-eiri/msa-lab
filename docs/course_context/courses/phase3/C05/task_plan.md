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

## 2026-11-23 · S02 实现与证据复核收口

- 已有三套实现：高复用 Gluon Baseline（loop 内 Q Operand）、同路径 Q Hoisted、高低复用对照 Low-Reuse（每 CTA 一个 hq、M16 仅 M0 有效）。
- n34/n256 六组运行日志、Oracle O/LSE、TTGIR/PTX 与编译资源均已在 `learn/phase3` 存档并远端核对；正式结论与指针见 [S02 Review](S02_REVIEW.md)。
- 真实物理变化：Q `local_load` / PTX Q `ldmatrix` 外移；Low-Reuse 的 Grid/Head 映射与 M16 Padding 混杂已明确。未做 SASS、NCU 或 S03 时延/吞吐测量，不预测获益。
- S02 的当前实现和正确性/编译对照工作已复核；Chapter Gate 的独立设计/优化与性能证据仍未完成。**不自动激活 S03**，等 learner 明确同意后再准备并启动相应 Start Card。

## 2026-11-23 · S03 正式启动 / Milestone A 复用性能调查

- Learner 在独立新窗口明确同意启动 S03，S02 已复核收口；教学入口 [S03 Start Card](S03_START_CARD.md)，章节目标与 Gate 仍以 [TASK](TASK.md) 为准。
- 调查对象固定为同一 Gluon Group-Fused 的 Baseline↔Q Hoisted、以及 Q Hoisted（High）↔Low-Reuse；固定数学合同、已有 n34/n256 fixture、C04 isolated benchmark 的计量经验。**先教一个机制，再由 learner 主导假设、控制变量、证据选择、执行和归因**。
- 第一轮新增机制：已确认 TTGIR/PTX 的 Q `local_load`/`ldmatrix` 循环外移与理论路径计数减少，为什么不直接等于 Kernel 时延下降；区分指令路径、资源、Latency Hiding、关键路径、Launch/调度与测量口径。后续按真实 observation 再进入公平热计时和必要 NCU/SASS。
- High/Low 是相同语义输入但物理成本不匹配的对照（CTA 2x/8x、M16 仅单有效行、Cache/并行机会混杂），不得将时间差单独归因为 K/V sharing；没有必要在 S03 强行新增一个“完美纯消融” Kernel。
- **启动状态而非实测结果**：没有新增 GPU、NCU、时延或吞吐数据；不代跑、不修改 learner-owned Kernel。原始实验将由 learner 自己执行并按既有 run/证据协议归档，Milestone A 与 Chapter Gate 均未完成。

## 2026-11-28 · S03 / Milestone A 收口，S04 未激活

- 工程对照与正式热计时已完成，见 [S03 Review](S03_REVIEW.md)；保留 Q Hoisted High。独立全账本/完整归因及结构设计能力留待后续自然消费者和 Chapter Gate。
- Learner 要求自主探索真实优化入口，不公开导师预审候选。待明确授权再准备/启动 S04；S05/C05 Gate/C06 未激活。
