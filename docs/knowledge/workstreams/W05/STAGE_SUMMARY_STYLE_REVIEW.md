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