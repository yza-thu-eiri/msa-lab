# P3-C05 · Findings

## S00 备课依据与已确认决定（2026-11-19）

- 原 C05 的 group-fused Main 核心设计已经在 C04 完成；未完成的是 matched lower-reuse 对照。C05 增加自主结构性优化闭环，不重复学 C04。
- C04 现有观察（见 [Handoff](../C04/HANDOFF.md)）：N8192/K8 Main 1.839 ms；64 regs/thread、10752 B dynamic shared、No Eligible 42.32%；循环中存在 Q LDSM 重复、跨 warp Max/Sum、布局转换以及 buffer/scratch 同步。不同证据统计口径不可混为时间，H1/H2 未因果区分；这些是候选入口，不是指定优化答案。
- 保留同一数学输入、support、head 语义与输出，先普通 Triton。复用对照可与结构优化共用证据；单纯配置扫描不足。具体 ownership、设计、假设、实现路径及测量细节尚未确定，由 learner 在 S01 以后主导。
- Gate 只先固定覆盖范围，在真实学习后细化任务与通过条件；C06 可选择原 C04 baseline，性能提升不是通过的必要条件。

后续仅写实际设计选择、发现、反证与未决问题；S00 无新实测。

## 2026-11-19 · 教学入口复核

Learner 确认原 S01 提示未有效引导学习，认可区分教学推进与工程设计。修订后受控模拟显示可以直接进入机制讲授，但首轮仍有旧知识重复、冷启动与续学停点混用的风险；本轮以同一二维 reduction 串联控制权和 layout，增加实际 C04 TTGIR 定位与具体可用表达，分开从头和续学入口。项目旧 ZIP/README/manifest 属 2026-07-26 历史版本，与当前路线/代跑合同冲突；按 [Workspace Bootstrap](../../../WORKSPACE_BOOTSTRAP.md) 明确 Git 真源，项目附件是否人工替换须单独确认。记录的是导师教学设计审查，不是 learner 学习进度或 Gate 证据；未新增 GPU/编译实验，不改学习状态。
