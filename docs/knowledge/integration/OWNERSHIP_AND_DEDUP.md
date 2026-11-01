# W90｜十个工作包的唯一知识归属与去重（2026-11-01）

> **目的**：回看某个机制时只打开一份主解释；真正要审计时再按链接回到原始证据。这里不覆盖任何原始 Archive、Findings、训练日志或用户聊天。此矩阵是 W90 集成整理的归属建议，待最后的用户抽样批准才进入正式课程。

## 1. 谁负责解释、谁负责证明

| 主题／常见重复点 | **唯一解释 owner** | 其他 Work 的职责（只链接，不再重写） | 跨稿校验结论 |
|---|---|---|---|
| GQA 共享 K/V、dQ/dK/dV、selected gradient 写回 | [W01 主稿](../workstreams/W01/V2_MAIN_REVIEW.md) | W03 只解释 KL 如何训练 Index；W07 只讲硬件执行，W09 只讲 evidence | 共享 KV 的数学梯度累加 ≠ 每个 GPU 线程的数据竞争 |
| raw block IDs → causal token support，局部查询可见位置 | [W02 主稿](../workstreams/W02/V2_MAIN_REVIEW.md) | W01 的 support consumer 只规定合法可见集；W03/W05 不另定排序合同 | W02 producer 的 canonical 排序比 W01 consumer 所需更严格，不矛盾 |
| local 排名最高、top-k 名额、无效块／-1 与 valid_count | [W02 主稿](../workstreams/W02/V2_MAIN_REVIEW.md) | W03 训练损失作用于**选中 token**，不能把 block count 当 token count | valid_count=有效块槽位数；不等于最终合法 token 数 |
| 谁选位置、谁算注意力及训练中的参数梯度 | [W03 主稿](../workstreams/W03/REVIEW_CANDIDATES.md) | W02 仅负责 Index→Main 前向接口；W04 的数值研究不复述梯度入门 | Index 参与 forward 不意味着离散 top-k 给它 LM gradient |
| FULL/SPARSE 切换和 exact resume | [W03 主稿](../workstreams/W03/REVIEW_CANDIDATES.md) | W06 研究**故意采用不同切换策略**的成本，不宣称其为 exact resume | 训练状态和受控干预是两种不同操作 |
| Router KL≈0.205 的拟合平台 | [W04 主稿](../workstreams/W04/FINAL_REVIEW.md) | W03 提供损失定义；W09 提供日志身份、W08 提供历史学习行为 | train KL ≠ 固定完整样本池 KL；R8 两者不应混写 |
| Coverage、attention mass、token 误差、forced-local | [W05 主稿](../workstreams/W05/REVIEW_CANDIDATES.md) | W04 只讨论 index 拟合；W06 讨论跨层和累计代价 | KL 下降或保留更多 mass 不自动意味着最终 NLL 更低 |
| 两层 FF/SF/FS/SS、传播、恢复和切换总代价 | [W06 主稿](../workstreams/W06/INTEGRATED_STUDY_GUIDE.md) | W05 提供单层输出后果；W03 只讲恢复语义 | 单层恢复速度不能外推任意深度 |
| warp shuffle、scan、barrier、CUDA Event/Profiler | [W07 主稿](../workstreams/W07/V2_MAIN_REVIEW.md) | W01 保存 Phase1 的 profiler 对照；W09 记录一次实验是否可审计 | 工作量/理论跨度与实际 GPU 延迟必须分开 |
| 用户当时独立提出/提示后纠错/教学本身问题 | [W08 审查](../workstreams/W08/STAGE_D_CHATGPT_EXPORT_REVIEW.md) | W01–W07 课程 Archive 是技术事实，不据此推断今日记忆 | W08 仅在证据能证明的限度归因；不得公开原始私人对话 |
| source/run/artifact/metric/claim 四个不同身份与核验 | [W09 证据主稿](../workstreams/W09/PROVENANCE_DECISION_MODEL.md) | W04–W06 负责科学解释；W10 负责文档元数据检查，不创建另一套 provenance 教材 | 重算日志≠重跑旧训练；Git 已推送≠当时 dirty patch 已保存 |
| Wiki claim 元数据、来源/链接 linter、更新撤回机制 | [W10 Schema](../workstreams/W10/SCHEMA.md) | W09 负责证据身份语义；W08 负责历史学习行为的隐私边界 | W10 linter 检查结构，**不证明结论正确或学习保持提高** |

## 2. 去重执行决定

1. **不复制** W04 的实验统计到 W09 Wiki 教材；W09 只提供可核验证据层级和定位链接。
2. **不复制** W08 私人事件明细到知识卡；只让归档链接其已公开的脱敏审查，实际学习困难不要冒充技术错误。
3. **不制造** W10 全章知识副本；它只定义可撤回来源的索引 schema/校验规则，原始观点仍由 W01–W09 负责。
4. **不合并** W03 / W06 对“恢复训练”概念的章节：前者是状态接续，后者是不同模式的受控对照。
5. **维持** W01–W07 的已验收正文主体与历史 archive，不因 W08/W09 补证就把过去的时点写成“当时已经有原件”。
6. **阅读入口只列主稿**；其他 Deep、Quick、实验审计和 CSV 作为按需依据，不强迫学习者在多个版本中选“最新版”。

## 3. 目前不应再改的东西

- W02/W03/W07 已有真人初始闭卷观测，但这不是跨周遗忘率测量；W08 旧聊天也不能替代未来真正的无提示新题。
- W04 三份 KL 原始末窗已独立复算；不能因此宣布 R0–R8 训练已经重跑或 dirty source 找到。
- W09 从本地原件恢复部分证据以后仍有不可重演的历史状态；旧版“未找到”保留为**当时的审查结论**，最新时间点看其更新文件。
- W10 有人工构造的 lint 通过记录，但未执行 Wiki 对 Archive+Review 的用户体验/答案正确率同源 A/B；因此不推广为正式知识库。

**质量裁决**：本表确认的是**文档层级 ownership 与跨工作包的陈述边界**；不能取代十个 Work 自身的逐条源文 QA。此阶段没有改任何训练源码、用户答卷、课程 Gate 或模型原件。
