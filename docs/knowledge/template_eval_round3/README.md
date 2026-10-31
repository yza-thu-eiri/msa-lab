# MSA · Round 3 跨 Work 独立模板评估

> **真人测试新入口（v2）**：[USER_VALIDATION_GUIDE_V2.md](USER_VALIDATION_GUIDE_V2.md)。旧 [USER_VALIDATION_GUIDE.md](USER_VALIDATION_GUIDE.md) 已被判题面不清且 W03 区分度不足，保留用于审计，不再作为当前考试入口。


**工作分支**：`knowledge/template-eval-round3`。**执行目标**：不再修改 W01–W07 的写作内容，而是判断哪种材料结构更能支持机制重建和新问题迁移，提炼 Template v3 并用一个未参与模板归纳的新材料检查泛化。

## 依序阅读

1. [FROZEN_CANDIDATES.md](FROZEN_CANDIDATES.md)：七个 Work 的固定 commit SHA 与候选入口。
2. [EVALUATION_PROTOCOL.md](EVALUATION_PROTOCOL.md)：题目如何独立设计、证据要求、可比性与评分门。
3. [EVALUATION_TASKS.md](EVALUATION_TASKS.md)：七类知识×三道未见过的任务，含来源锚和判分条件。
4. [COMPARATIVE_AUDIT.md](COMPARATIVE_AUDIT.md)：逐题比较候选正文能提供的推理条件与缺口；只报告**文档支持度**，不冒充真实用户答卷。
5. [TEMPLATE_V3.md](TEMPLATE_V3.md)：类型自适应写作协议与复习/证据层级。
6. [PILOT_WORKFLOW_DEBUG.md](PILOT_WORKFLOW_DEBUG.md) + [PILOT_EVALUATION.md](PILOT_EVALUATION.md)：用没有参与七类归纳的 Debug Workflow 文档验证模板选择。
7. [PROGRESS.md](PROGRESS.md)：已做/未做动作及后续用户真实记忆测试。

## 核心界限

- “独立”指**出题与审查不由 WXX 原写作 worker 操作，不在原分支上调优题目**；并不等于研究上的双盲 RCT 或不同模型被严格隔离后的记忆测量。
- 若回答正确来自评估模型自身预训练知识，而不是文档中可定位的机制，则**不能算材料增益**。
- 不为获得更好分数反过来修改 W01–W07；发现事实错误先登记 `FACT_BLOCKER`，由用户决定未来修复。
- Template v3 是候选，不自动进入 W90。用户仅在少量真实无提示复习题阶段介入；当前不宣称已证明长期保持率提升。

**现阶段授权范围**：仅 `docs/knowledge/template_eval_round3/` 的评估文档与本分支 AGENTS 窄权限例外；课程、本地 runs、W01–W07、W90 全部只读。
