# W06 · 下一轮前的定点收尾任务｜复杂系统架构与决策（A 主、S/D 辅）

> **执行分支**：\`knowledge/w06-p2-c07-gate\`；仅写 \`docs/knowledge/workstreams/W06/\`。  
> **现状**：已有 [INTEGRATED_STUDY_GUIDE.md](INTEGRATED_STUDY_GUIDE.md)、[STATE_OWNERSHIP_AND_MIGRATION.md](STATE_OWNERSHIP_AND_MIGRATION.md)、[SCHEDULE_EXPERIMENT_DESIGN.md](SCHEDULE_EXPERIMENT_DESIGN.md)、[FINAL_REVIEW.md](FINAL_REVIEW.md)、[QUICK_RECALL.md](QUICK_RECALL.md) 与 [V2_QUICK_RECALL.md](V2_QUICK_RECALL.md)。问题是入口竞争与多个版本重复，不是缺少第五份综合正文。  
> 先阅读 \`AGENTS.md\`、[V2_DISPATCH.md](V2_DISPATCH.md)、[V2_COMPARISON.md](V2_COMPARISON.md)、[V2_QA.md](V2_QA.md)，事实以 \`learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282\` 为准。

## 1. 目标：一条默认阅读路径，而不是一篇新总结

建议选择：
- **Quick / 不看答案先尝试**：[V2_QUICK_RECALL.md](V2_QUICK_RECALL.md)：4 个高密度系统决策冷启动题。
- **唯一 Main / 解释与重建**：[INTEGRATED_STUDY_GUIDE.md](INTEGRATED_STUDY_GUIDE.md)：状态权威 → 同权重四态因果 → 共同质量/累计成本 → 证据层级 → Gate。
- **Deep Dive，按需**：[STATE_OWNERSHIP_AND_MIGRATION.md](STATE_OWNERSHIP_AND_MIGRATION.md) 与 [SCHEDULE_EXPERIMENT_DESIGN.md](SCHEDULE_EXPERIMENT_DESIGN.md)。
- **Alternative/Archive**：\`FINAL_REVIEW.md\`、旧 \`QUICK_RECALL.md\`、\`REVIEW_CANDIDATES.md\`；保留 Git 文件，但**不要把它们与 Main 并列推荐**，除非发现显著覆盖差异需要独立入口。

每个文件只承担一项清晰任务：冷启动检验、完整机制解释、难点深挖、历史候选/来源。不要复制三张 SVG、改写新教材或再生 \`V3_MAIN_REVIEW\`。

## 2. 三类读者任务：必须用它们验证入口裁决

1. **两份 step20000 checkpoint 的唯一训练 authority**：仅从相同 step 能否合并 Main/Adam？怎样区分 layer0 Index weights 初始化、optimizer state、RNG/data cursor、mode intervention 与 exact resume？哪些内容需要在同一个阅读入口才能连起来？
2. **FF/SF/FS/SS 同状态因果**：support unchanged 仍可产生连续层间扰动、\`I=L_SS-L_SF-L_FS+L_FF\` 的解释与边界。哪份材料能避免“不是 support flip，所以无传播”或“I 非零就是误差放大”？
3. **FS/SF 切换决策**：为什么只看第二次 jump 会误判？共同质量目标 \`Q\`、comparator、相同 horizon/dtype、累计 FULL-layer 成本、Main logical pairs 和实际 wall time 如何分层？哪份帮助用户根据可观测证据决定同步还是分段？
4. **证据强度**（可加）：7×4 population、100-step training、历史 Gate 77 tests 分别证明什么？为什么不够证明最终 held-out recovery 或生产长上下文吞吐？

用**至少三项**完成相对比较（建议四项全做），逐项写 main/deep/quick 何者能够完成、为何；不把某个 QA 结论或图的存在直接当作读者理解证据。

## 3. 现有原始实验新证据只用于限定事实

Stage G 中 C07 28 batch JSON 已由 ChatGPT Reviewer 读取，并独立核对 7 checkpoints×4 batches 的 21 个摘要均值，审查记录见 [R2](https://github.com/yza-thu-eiri/msa-lab/blob/knowledge/local-codex-extraction/docs/knowledge/local_extraction/review_handoff/REVIEWER_FINDINGS_STAGE_G_R2.md)。这支持**聚合一致性**，不等于重跑 CUDA，也不覆盖已有的 Gate 77-test、SIGILL 失败源或完整收敛证据。

如果新增入口引用此核查，只应表述为 “原始 batch JSON→summary mean 独立复算一致”，不能再升级到 kernel/prod 或长期训练结论；不必复制原始文件到 W06。

## 4. 本轮交付

**新增一份** \`REVIEW_ENTRYPOINT.md\`，要包含：
1. 唯一正式 Main 候选、默认 Quick、两个 Deep Dive 的角色与阅读顺序；
2. \`FINAL_REVIEW\` 与 \`INTEGRATED_STUDY_GUIDE\` 的 **至少 3 项 head-to-head**：针对同样的 C07 任务，各自解决的认知操作、前者有没有**独有**不可替代内容、冗余在哪里。如果有独有内容，指向专题或记录未来整合位置；不要因为简短就断言内容薄弱。
3. 一张“目的→推荐入口→所需深度→适用边界”的小表；把“第一次理解”“遗忘后回看”“先测自己”“查原始证据”分开。
4. 不应自动进入的区域：多层长上下文、在线最优 schedule、P3 Kernel、完整 held-out recovery。
5. 输出结论 \`MAIN_SELECTED=INTEGRATED_STUDY_GUIDE / QUICK_SELECTED=V2_QUICK_RECALL / DEEP=2 / user_acceptance=PENDING\`（除非有证据推翻，写出理由）。

如现有 \`V2_COMPARISON\` 曾同时将旧 Quick 与 FINAL_REVIEW 当并列主稿，仅允许追加简短勘误/入口裁决引用；不改写原历史观察。已有两类 Review 的内容事实仍维持原样。

## 5. 完成门

引用与 SVG 链接校验；现有主稿/专题无内容覆盖或删除，W00 diff 仅 W06 目录；不改原课程、源码、其它 worker、W90；commit/push W06 原分支，回报 SHA 与入口路径，然后 **STOP，等待下一轮跨类型、未见过题目的独立比较**。不能声称新阅读层级已实测提高保持率。
