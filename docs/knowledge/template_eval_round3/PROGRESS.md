# Round 3 工作进度真源

**工作分支**：`knowledge/template-eval-round3`。本轮属于用户授权的独立文档审查与模板设计，**不修改冻结七个 WXX**；分支尚未授权 W90 正式集成。

| 阶段 | 工作 | 当前状态 | 实际产物 / 证据 |
|---|---|---|---|
| 3A-1 | 创建独立分支、写窄权限例外、冻结七个 SHA | **DONE** | [FROZEN_CANDIDATES](FROZEN_CANDIDATES.md)、本分支 AGENTS |
| 3A-2 | 定义可比性与评分 | **DONE** | [EVALUATION_PROTOCOL](EVALUATION_PROTOCOL.md) |
| 3A-3 | 设计七类×三题及标准判据 | **DONE** | [EVALUATION_TASKS](EVALUATION_TASKS.md)、[ANSWER_KEYS](ANSWER_KEYS.md) |
| 3B | 对冻结候选做同题静态来源支持度比较 | **DONE_WITH_SCOPE** | [COMPARATIVE_AUDIT](COMPARATIVE_AUDIT.md)：21/21 个任务逐项评价，未运行隔离 answerer |
| 3C | 提炼类型适应写作协议 | **V3_1_CANDIDATE_WRITTEN** | [Template v3.1](TEMPLATE_V3_1.md) 接续 [v3.0](TEMPLATE_V3.md)；仍非个人长期记忆效果证明 |
| Pilot | 用非七类归纳材料检验结构可迁移性 | **DOCUMENT_PASS_WITH_SCOPE** | [PILOT_WORKFLOW_DEBUG](PILOT_WORKFLOW_DEBUG.md)、[PILOT_EVALUATION](PILOT_EVALUATION.md)；新增 P 类建议 |
| QA | 素材引用、边界、独立算术规则检查 | **DONE_WITH_SCOPE** | [ROUND3_QA](ROUND3_QA.md)，10 项解释器断言 |
| User validation | 用户无提示作答 + 看稿修复 + 延迟复查 | **V2_BASELINE_RECEIVED / FEEDBACK_RECORDED** | 用户已提交 W02/W03-A/W03-B/W07 的 v2 闭卷作答；逐题观测见 [USER_VALIDATION_V2_OBSERVATIONS.md](USER_VALIDATION_V2_OBSERVATIONS.md)，尚未执行复习后变式及延迟复测 |
| W90 | 正式整理归位与合并 | **WAITING_USER_W01_W07_ACCEPTANCE_DECISION** | 七份接纳建议与最小修补已完成；W08–W10 仍按原验收流程；不自动集成 |

## 2026-10-31 · Round 3 收口检查点

- `TEMPLATE_V3_1.md` 已提交：保留 v3.0 类型自适应结构，新增用普通中文恢复场景/术语与具体单位、题目区分度、笔误/题面缺陷归因；加入可选 P 类型，不重写七份旧稿。
- `W01_W07_FINAL_AUDIT.md` 已逐份核对冻结 Main 与 W03/W04/W06 Quick/入口，形成具体差异和最小修补表；`READER_ENTRY_BRIDGES.md` 提供 W90 可选短入口。
- `ROUND3_FINAL_ACCEPTANCE.md` 提出 W01、W05 完整接纳建议，其余 W02/W03/W04/W06/W07 为**保留主体、最小修补后接纳建议**。这是 reviewer 建议，不是用户已验收。
- 已核对原 `knowledge/dispatch-base/docs/knowledge/dispatch/W90_INTEGRATION.md`：W90 必须逐支重新按 source/QA/专属路径验收；W08/W09/W10 不在本轮 W01–W07 类型终审范围内；`learn/phase3` 不自动接入。
- **当前状态：`REVIEW_COMPLETE_WITH_CONDITIONS / WAITING_USER_W90_DECISION`**。用户不必继续答题；需要用户明确指定是否可以开始 W01–W07 的串行 W90 验收与修入口。

## 当前可交付结论

- 已有足够文档级证据提出 **Template v3.1 作为拟接纳协议**（保留 v3.0 历史版本）；目前未证明它改善真实学习成绩或延迟保持率。
- 最值得继续保留的结构：W01 数学轴/梯度、W02 算法中间态与 fault fixture、W03 safe point/gradient probe、W04 诊断两模式、W05 条件数学+功能反例、W06 authority/成本/决策、W07 线程状态与同步。
- 新样本显示调试流程适合独立的 P（操作与排错）类型；已作为 **v3.1 可选分类**增补，而非悄悄覆盖 v3.0。
- W04 的 R2 末窗原文缺口已于 2026-10-31 **独立复核关闭**：远端读取 R4/R5/R8 各 1000 条 JSONL，核对 train KL mean/std，另核对 R8 full-pool 200 条；详见 [独立审查 R3](https://github.com/yza-thu-eiri/msa-lab/blob/knowledge/local-codex-extraction/docs/knowledge/local_extraction/review_handoff/REVIEWER_FINDINGS_STAGE_G_R3.md)。此项不等于重跑训练，也不改变冻结候选 SHA。
- W06 旧 `REVIEW_CANDIDATES` 导航指向 `FINAL_REVIEW` 的小冲突应在用户授权 W90 后统一，不重新开启 W06 写作。

## 用户下一动作

**无需再做重复闭卷题或派 Codex 重写旧稿。** 当前唯一需要用户参与的是：阅读 [Round 3 最终收口报告](ROUND3_FINAL_ACCEPTANCE.md)，明确是否同意按照其中的七条建议启动 **W01–W07 的逐支 W90 验收与最小修补**。这不包含 W08–W10 的验收，也不授权自动合并到 `learn/phase3`。

**状态**：`REVIEW_COMPLETE_WITH_CONDITIONS / WAITING_USER_W90_DECISION`（真人 v2 闭卷已记录；复习后迁移与隔周保持仍未测）。 
