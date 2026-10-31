# W05｜阶段总结与技术复习手稿审查

**来源**：核对 W00 派工卡 W05、W05 SOURCES/CLAIMS/REVIEW_CANDIDATES/QA/HANDOFF、用户提供的 Phase Summary 模板，以及历次用户反馈。此次只进行手稿实用性审查，不重验历史 GPU 实验。

## 审查结论

- `source_fidelity=PASS (historical-text scoped)`：44 条来源主张、S1/S2/S3 证据链和数值边界保留；本地原始 runs 仍待只读核对。
- `technical_explanation=PRELIMINARY_OK`：v4.1 以三个技术问题组织机制与实验设计；必要数学、固定预算、同权重对照和假设限定基本齐全。
- `reader_usability=PRELIMINARY_OK, user_final_approval=PENDING`：用户反馈“看着还不错”，不是完全确认，更不证明长期记忆。
- `learner_retention=UNCONFIRMED`，`raw_artifact_coverage=PARTIAL`，`integration=NO`。

## 具体意见

1. **保持 v4.1 的技术密度，不再进行统一去术语或科普式重写**。使用 support、attention mass、NLL、Oracle、checkpoint 等精确术语；首次出现时明确所指对象、计算/判断意义。
2. 只保留有解释价值的三条机制关系：丢失质量与 Value 差异共同决定输出误差，logit 竞争对 NLL 的分解，同一模型参数下两种执行方式的损失差。其余基础公式按需要文字说明。
3. 保留两张有用的示意图：两个 block slot 下 local 的机会成本、共同训练起点分叉后各终点的同权重评估；图为概念示意，**不是历史数据图**。
4. 不拿平均 Coverage 很接近来抹去尾部反例，不拿 stage100 endpoint drift 代替另一次每5步追踪的 transition/ABA；不把短程单层结论推广为多层、长期或 Kernel 加速保证。
5. `CLAIMS.md` 仍是来源核验账本，不需要将44条数据全部复制到 Review；成熟 `MSA_ROUTER_REVIEW_GUIDE.md` 仍是完整历史读者版的入口。

## 对阶段总结模板的特殊要求

阶段总结应简明保留 C06 的工程/研究决策链、有效的证据和下游 P3 能复用的合同；技术手稿负责解释为什么。两者不能合并成一个不断膨胀的文档。对“学会了什么”按工程完成、历史作答、当前保持三层表达；后两层未获充分证据时明确标未知。

## 当前引用版本及待办

- **当前手稿唯一候选**：`REVIEW_CANDIDATES.md` **v4.1**。HANDOFF 内的 v2/v3 为历史反馈过程，不应再作为最新写作要求。
- 仍应向用户进行最后的使用体验验收，保留本地 Codex runs 的后置只读补查。不得从 `source_fidelity=PASS` 推断 `user_accepted`。
- W90 只根据已接受的内容做正式知识归位；本分支现在不自动合并。
## v2 纠偏：以用户原始派工词为验收真源（2026-10-31）

**本页 v1 把 Phase Summary 与个人技术手稿作为主要目标，容易偏离 W05 的当前工作包合同。** 正式派工为 `knowledge/dispatch-base/docs/knowledge/dispatch/tasks/W05_p2-c06-function.md`：`SOURCES → CLAIMS → REVIEW_CANDIDATES → QA`，只负责 C06-C/D 功能后果/选择政策/训练适应，不覆盖 W04 或 W06，也不更改正式学员笔记或 Phase Summary。

- 44 条历史文档主张对应三个小阶段，来源与统计口径按原文检查，可以保持 `source_fidelity=PASS (bounded)`；本地 runs、checkpoint/完整 GPT 对话仍为 PARTIAL，非本次实际重跑。
- 用户初步认可 v4.1 技术手稿，保留其必要公式、术语定义和两张机制示意图；不再为降术语而过度科普。但 `reader_usability=PRELIMINARY_OK` 不能替代最终用户 acceptance。
- **派工层面的保留意见**：W00 明确要求“Review 候选小而可复习，已有成熟正文只引用”。由于 `MSA_ROUTER_REVIEW_GUIDE.md` 已是正式的完整 Router 回顾，v4.1 应作为**独立候选/技术解释增量**，W90 必须检查三段核心内容与现有读者版的重叠，选择增量而非整篇复制成为第二份 Router Review。
- 2026-07 的 `PHASE_SUMMARY_TEMPLATE.md` 只给 Phase Gate 后的跨阶段总结规定字段，**不新增 W05 Phase Summary 交付义务**；历史 C06 实验与 7 月 packet 设计有差别时，以冻结 GitHub 原文叙述实际结果。
- 结论：`source_fidelity=PASS (bounded)`、`personal_manuscript=PRELIMINARY_OK`、`final_review_dedup=PENDING_W90`、`source_coverage=PARTIAL`、`learner_retention=UNCONFIRMED`、`user_acceptance=PENDING`、`merge=NO`。

完整的 W03/W05 共同比对请见用户可下载的 `W03_W05_Dispatch_Prompt_Aligned_Review_v2.md`（不在本分支写入跨 worker 正式文件）。
