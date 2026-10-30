# W05 · SOURCES｜C06-C/D 阶段 1：token 功能后果

> W05 是一个更大的独立工作包。本批**只处理 C06-C 的固定 checkpoint 配对回放、四类 token 和 58 个反直觉翻转**。Oracle/forced-local、C06-D 真实训练切换属于本工作包**后续批次**。冻结原始课程来源：`be0f2c8df17592b4a000fc71f8e7c85b79a5c282`。所有新文档只写 `docs/knowledge/workstreams/W05/`。

## 本批实际读取与核对

| 只读来源 | 实际读取范围 | 如何使用 | 未覆盖 |
|---|---|---|---|
| `docs/course_context/courses/phase2/C06/findings.md` | L357–529 | 四历史 checkpoint 对照、layer1 传播、83,616 token 全量导出、四 cohort 与 odd flip 回放、下一步 Oracle 的提案 | 本批不评价 L530–726 的 forced-local/C06-D 结果 |
| `docs/course_context/courses/phase2/C06/progress.md` | L545–635 | paired audit、脚本首次失败/修复、离线 cohort 和 58 token replay 的实际研究流程 | 后续训练与其它 run 的执行记录不在本批 |
| `docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md` | L452–705 | 主案 IV 与 token 案例第 15–17 节的论证、指标与否定边界 | 主案 V、VI 留待 W05 后续阶段；V 前的 B2.5 非本批 |
| `docs/learning/MSA_ROUTER_REVIEW_GUIDE.md` | L103–176 | 检查已有 Router 阅读版对功能后果的覆盖，避免另造完整教材 | 全书其他章节尚未在本批逐段核对 |
| `docs/course_context/courses/phase2/C06/HANDOFF.md` | L1–84 | 确认 C06 历史归档闭环、数据源/运行目录与本地 runs 未进入 Git 的事实 | handoff 是摘要而非原始 JSON/CSV |

## 来源可访问性与分级

- **Document-reported**：上述统计数字和脚本执行情况由 P2 历史仓库文本报告；本轮是原文**相互核对**，**不是重新计算** CSV 或独立重放 GPU。
- **Runtime artifacts local-only**：来源将 token CSV、summary JSON、cohort CSV、odd-flip casebook 指向 `runs/c06_c_historical_paired_audit/`。C06 Handoff 明确说明 `runs/checkpoint` 不受 Git 备份保证。后续需要 Codex 在原本地环境只读盘点，**没有证据认为本地已经丢失**。
- **Conversation evidence**：当前可恢复的历史学习对话没有提供本次 C06-C 的完整用户逐字答复。Findings 的 “Learner review established” 是**文档记载的历史判断**，不等于当下长期掌握；用户是否能独立回忆保持 unknown。
- **Excluded / deferred**：C06-B2.5 KL fitting 是 W04；C07 两层交互是 W06；C06-C 的 mass-Oracle、forced-local 与 C06-D training dynamics 将由 W05 第二、第三小阶段独立处理。

## 阶段完成条件

本批只要求 `CLAIMS.md` 的 token-level 主张逐条对应上述冻结来源、`REVIEW_CANDIDATES.md` 只提炼未在阅读版充分展开的模型、`QA.md` 完成不少于 8 条原文一致性抽核，并明确 source coverage 的限定。不自动改变课程总结或正式 Wiki。

## S2：Oracle / Support-policy 文档追加覆盖

- `docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md` L706–855：主案 V 的全部决策表、第 18–22 节，包含 Oracle/support mismatch、`N_eff` 及 group teacher 边界、recency offset、合法 forced/unforced 和 legal fault 降级。
- `docs/course_context/courses/phase2/C06/findings.md` L505–614：原始数值/实验范围/源报告中的首轮错误、FP32/BF16 问题分级。
- `docs/course_context/courses/phase2/C06/progress.md` L635–713：Oracle 局部重放的批次证据、morphology 重跑、forced-local 的部分 CSV 被弃用及正式导出。
- `docs/learning/MSA_ROUTER_REVIEW_GUIDE.md` L140–177：确认已有阅读版已讲清 Oracle 与 forced-local 结论；不重建竞争版本。

**S2 限定**：实际本地 `runs/c06_c_historical_paired_audit/` 的 JSON/CSV/manifest 尚未取得；所有数据仍为 `source-reported`。S2 的“文本符合原文”与“数据被本轮独立复算”不同。

## S3：真实训练切换和 support time series

- `docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md` L846–930：主案 VI，第23节分叉/endpoint/trajectory/closure 原因与数值。
- `docs/course_context/courses/phase2/C06/findings.md` L614–726：D 的 safe intervention design、100-step endpoint 与5-step trajectory（包括两套 endpoint 的不同分母和来源）、最后的 learner closure。
- `docs/course_context/courses/phase2/C06/progress.md` L713–797：准备阶段 `prepared_not_started`、正式各100步、从20k另起的trajectory配对、native exit139的处理和最终 closure。
- `docs/learning/MSA_ROUTER_REVIEW_GUIDE.md` L177–261：问题四、当前已知/未知和成熟读者版复习入口；已确认 W05 不应新增竞争的第四份总结。
- `docs/course_context/courses/phase2/C06/HANDOFF.md` L1–66：历史 Gate 已关闭及 run 在本地的声明；其 Linux/TensorBoard 地址不等于当前服务在线。

## 全工作包漏项补读与外部来源确认

- `C06/findings.md` L269–356：C06-C 进入前 layer-position fairness、Coverage 的 GQA group teacher 合同、first-pass 四个 conceptual arms、后续按已观测 gap 收缩的判别范围。**其中初始设计里的 Fault arm 不是“已运行”**；后期被自然 support 反事实取代。
- `C06/progress.md` L515–545：layer0 matched control 与 C06-C evidence standard，确认初始化/执行对照口径。
- `ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md` L25–93：总案地图、三种 BF16 嫌疑分别处理；W04 所有 KL fitting 数字仅为上下文，不属于 W05 主张。
- 已检索本项目历史对话相关材料，**未恢复 2026-10-19–23 C06-C/D 的用户逐字完整消息链**；仅有当前仓库 Findings/Progress 的 learner-review 记录和课程主题汇总。这部分记 `summary-reported`，不是 `verbatim-user-confirmed`。不可因此得出用户现在完全掌握 C06。

## W05 最终覆盖界限

- `text_scope=C06-C/D COMPLETE`：W05 职责内的冻结 Findings、Progress、Handoff、Router Playbook 主案 IV–VI、阅读版问题二至四、必要上游过渡已读并比对。未逐字通读 Router Playbook 的 W04 主案 I–III、W06 主案 VII，不计入 W05 必需覆盖。
- `historical_source_coverage=PARTIAL`：原始 C06-C/D 的本地 runs/checkpoint、部分当时 Codex 对话/dirty patch、全量 GPT 逐字聊天依然未被当前环境验证；定向本地补查可后置，不必把这些内容伪装成“技术 Gate 未通过”。
- `review_content=COMPLETE_CANDIDATE`：W05 可以进入**用户文档质量验收**，不表示 learner retention 已确认或可直接合并。
