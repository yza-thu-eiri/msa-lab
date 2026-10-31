# W05 · 下一轮前的定点收尾任务｜数学机制与功能实证（M 主、D 辅）

> **执行分支**：\`knowledge/w05-p2-c06-function\`；仅写 \`docs/knowledge/workstreams/W05/\`。  
> **默认决策（可通过证据反驳）**：\`KEEP_EXISTING\`。当前 [REVIEW_CANDIDATES.md](REVIEW_CANDIDATES.md) **v4.1** 已是可用的主学习手稿，本轮**不准为了完成 V2 派工而再造一篇 Main**。  
> 先读 \`AGENTS.md\`、[V2_DISPATCH.md](V2_DISPATCH.md)、[STAGE_SUMMARY_STYLE_REVIEW.md](STAGE_SUMMARY_STYLE_REVIEW.md)、[CLAIMS.md](CLAIMS.md)、[QA.md](QA.md)、[REVIEW_CANDIDATES.md](REVIEW_CANDIDATES.md)，事实源为 \`learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282\`。

## 1. 这次比较的核心问题

W05 的正确目标不是重复 R0–R8 的优化诊断（那是 W04），也不是综合 C07 多层策略（那是 W06），而是**阅读者是否能根据数学机制和同权重实验，自己判断稀疏 support 对真实功能的影响**。

用以下三个 **head-to-head 文档适配任务**，对照旧早期 review/当前 v4.1 与现有 [MSA Router Review](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/MSA_ROUTER_REVIEW_GUIDE.md)。如果旧稿不在当前 Git 文件，追溯该 branch 的历史提交并附 SHA；不能把早期目标语义补造。

1. **数学功能链**：用户忘了为什么相同 dropped attention mass 会导致不同输出损伤；哪个材料能恢复 \`O_sparse − O_full = m(μ_S − μ_discard)\` 的假设、推导含义、Value 影响、后续 logit/NLL 区别？不能拿残差降低 relative RMS 冒充绝对误差消失。
2. **选择目标错配**：Mass-Oracle 的 Coverage 更高，是否足以保证 NLL 更低？哪个材料能同时解释受约束 top-2、forced-local 机会成本、Oracle 对 NLL 的非最优性，以及仅凭均值会漏掉哪类尾部？
3. **训练适应与 support 轨迹**：\`g(theta)=L(theta,sparse)-L(theta,full)\` 为什么必须同权重？100-step endpoint、另一次 trajectory5、transition 与 A→B→A 哪些能/不能互证？哪些结论不能推广到多层或长期。

比较时明确 **W05 的 v4.1 相对原短卡是否增进了可重建性**，也明确它相对成熟 Router Review 是否有**独有知识增量**；不是因为“文长”或“公式多”就得高分。

## 2. 主文中需要核查，而非再改写的内容

核查以下关键事实与边界是否仍然原文保真：
- 公式需要固定 same query/attention scores，\`0<m<1\`；Mass-Oracle 只是同预算同 local 约束下的 Coverage upper bound，不是 NLL upper bound。
- token-level \`83616\`、\`3951\`、\`1175/691\`、特殊 \`30/28\` 案例分母、BF16 排名并列规则与 NLL 方向。
- Coverage \`0.957631/0.962351\` 与 forced/unforced NLL \`1.656358/1.653112\` 属不同实验策略/条件，不能随意跨条件解释。
- \`step20000\` 共用 FULL anchor 的 100-step paired train、\`g(theta_F)\` 与 \`g(theta_S)\`，和另外启动的 trajectory5；其 endpoint churn \`3.2715%/4.1667%\` 不等于独立短轨迹的 \`3.337%/3.988%\`。

本地证据若需辅助核验，可以看 [Stage G evidence](https://github.com/yza-thu-eiri/msa-lab/tree/knowledge/local-codex-extraction/docs/knowledge/local_extraction/review_handoff)，**但只将实际已读到的源声明为核验**。不执行新训练；不得因为其他 worker 的报告写了“PASS”就自动升级为本 Work 真实重算。

## 3. 交付物：只补 2 个文件

1. **\`V2_COMPARISON.md\`**：明确 \`KEEP_EXISTING\` / 如确有 source 错误才说明点修理由；至少 3 个上述恢复任务的旧稿↔v4.1↔成熟 Router Review 实质对照；F/T/R/X/N 0–3 粗等级与源/段落引用；说明 v4.1 的必要公式、必要示意图为什么不是装饰或重复。
2. **\`V2_QA.md\`**：不少于 8 个高风险技术断言/数值/边界的来源级检查，包含真实证据层级、对齐的分母/horizon、审查未覆盖项、去重和链接检查；\`user_acceptance=PENDING\`。原始 run 与冻结文档来源分别列示，不能用后者代替前者。

**不新增** \`V2_MAIN_REVIEW\`、\`V2_QUICK_RECALL\` 或新图；如发现 v4.1 中实质错误，先在 QA 标注问题和最小修复建议，不在本轮无声重写已获用户初步认可的原稿。

## 4. 和下一轮比较的关系

把 v4.1 作为 **数学机制 + 功能实证类正样本候选**；输出的是可对比的结构与明确缺点，而不是“证明本类型只此一种形式”。至少指明一个本稿在新问题上可能失效的地方（例如只给相同 dropped mass 但 Value 分布相异的输入、或 Oracle 选择 NLL 相反的条件），由**下一轮独立 reviewer**设计未见过的迁移题；本 Work 不自行挑最容易答的题证明自己。

## 5. 完成条件

仅新建两个 V2 文件，旧版不覆盖；相对 W00 仅 W05 目录变化；交叉链接可读；关键 8 项源合同有明确证据或 UNKNOWN；源文 vs 新计算 vs 用户理解不混；提交/push W05 分支，报告 SHA + 两文件链接，然后 **STOP**。无需等 Stage D 的 ChatGPT 全量导出，也不得借此自动合并 W90。
