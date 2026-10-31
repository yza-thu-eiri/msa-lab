# W04 · 下一轮前的定点收尾任务｜实验诊断（D 主、M 辅）

> **执行分支**：\`knowledge/w04-p2-c06-fitting\`；仅写 \`docs/knowledge/workstreams/W04/\`。  
> **现状**：已有 [FINAL_REVIEW.md](FINAL_REVIEW.md)、[REVIEW_CANDIDATES.md](REVIEW_CANDIDATES.md)、[V2_QUICK_RECALL.md](V2_QUICK_RECALL.md)、[V2_COMPARISON.md](V2_COMPARISON.md) 与完整的 Router 历史教学资料。V2 的结论是 \`MICRO_REVISE\`，不是再编一套 C06 大纲。  
> 阅读 \`AGENTS.md\`、本 Work 的 [V2_DISPATCH.md](V2_DISPATCH.md)、[V2_QA.md](V2_QA.md) 和上述正文，遵守冻结来源 \`learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282\`。

## 1. 现在要解决的问题

**不是改写 R0–R8 研究史，而是决定读者究竟该打开哪个文件。** 目前 \`FINAL_REVIEW\` 与 \`V2_QUICK_RECALL\` 都正确，但角色不同：
- **Main / 解释**：建议 \`FINAL_REVIEW.md\`，清楚提供异常→竞争解释→判别操作→实测→剩余假说。
- **Active Recall / 遇到新平台先做题**：建议 \`V2_QUICK_RECALL.md\`，问题先行、先选 probe 后查答案。
- **Archive / 索引**：旧 \`REVIEW_CANDIDATES.md\`，已成熟的 [MSA Router Review](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/MSA_ROUTER_REVIEW_GUIDE.md) 负责全章历史背景；技术主张仍由 \`CLAIMS/SOURCES\` 查证。不要把三层都称为平级“最终主稿”。

如果独立比较确实推翻上述推荐，可以改变**入口裁决**，但必须说明具体重新进入任务的原因，不能因为哪份篇幅长就选哪份。

## 2. 三项相对比较，直接写出决策理由

对以下需求各选出第一入口，并指出哪份正文至少遗漏一项：
1. 用户只记得 \`KL≈0.205\`，忘了为什么：需要恢复 gradient/optimizer、moving teacher、固定池实验、函数/row-level 平台的证据收缩链。哪份最少跳转即可独立解释？
2. 用户面对**新出现**的“Index 参数有更新、KL 却平台”情境，尚无 R0–R8 数字：需要自己列出至少三个竞争假设、最小 discriminating probe 和停止/继续依据。哪份不先泄露答案？
3. 用户要核验 R3/R4 matched 1×/10×、R6 8 vs 32、R8 rotating 的公平性：需要真实 source、same measured objective、pool passes/optimizer steps、seed/precision 否定边界。哪份适合查账而不混合指标？

文档对应的建议是 **Main / Quick / Source** 三个使用模式，不要以“二选一 winner”消灭功能互补性。

## 3. 本地新证据的处理规则

W04 原始记录的交接与此任务**并行、边界独立**。历史 R4/R5/R8 的 \`metrics_last20k.jsonl\` 曾因导出器使用 \`step\` 而不是 \`global_step\` 变成空记录，详见 [审查 R2](https://github.com/yza-thu-eiri/msa-lab/blob/knowledge/local-codex-extraction/docs/knowledge/local_extraction/review_handoff/REVIEWER_FINDINGS_STAGE_G_R2.md)；**用户说本地已修复，远端修复能否独立读取尚需核验**。不得宣称 W04 数值已被本 Work 重新计算；主入口决策不需要等所有本地历史修复完成。

- 若本次已经能读取完整真实 \`metrics_last20k\`：仅添加一小段 Evidence Status，明确实际核对的样本数、field、mean 和原文链接。
- 若不能读取：标 \`HISTORICAL_SOURCE_REPORTED / REMOTE_RAW_PENDING_REVIEW\`，不阻止 **文档入口决策** 完成。
- 不改变原 R0–R8 指标，不复制 W09 原始数值 catalog，不对未见 source 出具独立“PASS”。

## 4. 本轮交付

**新增一份** \`REVIEW_ENTRYPOINT.md\`：
- **默认入口唯一**：\`FINAL_REVIEW.md\`（如据三个任务选另一份，写明理由）。
- 明确 \`V2_QUICK_RECALL\` 是“复习前先测试”、\`REVIEW_CANDIDATES\` 是“历史速查”、Router Review 是“深证据参考”，避免相互重复。
- 一张简短「目的 → 打开哪篇 → 可完成的认知操作 → 仍缺什么」表。
- 对于至少三项比较给出选择理由和文档定位。
- 列 **DO_NOT_DUPLICATE** 边界（不新增 Router 研究综述、不将现有两卡扩充成新教材）。
- 结尾写 \`MAIN_SELECTED / QUICK_SELECTED / FACT_COVERAGE_BOUND / USER_ACCEPTANCE_PENDING\`。

如原 \`V2_COMPARISON.md\` 在并行 FINAL 版本前后有旧口径矛盾，只允许**追加非常短的交叉说明**，不重打分、不重写旧审稿历史。优先保持现有 V2 QA 不变，真实数据校验另由 local-extraction 负责。

## 5. 完成与停止

以四个真实材料执行上述三项文档适配性对照，不等同于用户无提示测验。核查入口相对链接、W00 diff 仅 W04 目录。不要修改原 \`FINAL_REVIEW\`、旧卡、V2 Quick、CLAIMS、课程或其他 work；commit/push 当前分支，回报新入口文件和 SHA，**STOP，交给下一轮独立 cross-work reviewer**。
