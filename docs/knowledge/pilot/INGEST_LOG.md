# 增量 ingest 审计记录

## 2026-10-30：历史证据补充，不是新设备实验

- **来源**：固定版本的 `ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md` 主案 I–VII、C07 Findings 和 Gate P2；未启动新 GPU，也未取得用户未 push 的 raw runs。
- **产生的新概念页**：`optimizer-function-gap.md`（梯度/参数位移与多 row 目标之间的隔离）、`sparse-transition-dynamics.md`（静态 gap/动态适应/层间传播/累计成本）。
- **修订已有概念页**：`support.md`（forced-local 与质量权衡）、`routing-evidence.md`（质量分层和 top-1 双向迁移）、`README.md`（导航）。
- **保留的冲突/未知**：`didx=16` 并非被唯一证实为 KL 平台根因；BF16 不是 KL 平台的唯一原因；mass-Oracle 不是 NTP Oracle；两层稳定性不代表四层/长上下文稳定性。
- **没有做的事**：没有宣称真正验证 Wiki 检索效率、LLM 增量写入的自动性、跨端性能实验或学习保持；不能把本次受控人工/模型整理看成完全自动化 ingest 已通过。

参考复盘：[七案决策索引](../../course_context/P2_ROUTER_INVESTIGATION_DECISION_INDEX.md)。
