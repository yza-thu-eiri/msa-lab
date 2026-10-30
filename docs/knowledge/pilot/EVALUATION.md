# Wiki 对照评价：预注册问题

> A = 现有 Archive+Review；B = 本试点 Wiki。以下是评价设计，不是已经做完的用户实验。

1. 数学 GQA sharing 为什么不保证 HBM IO 减半？（[GQA](gqa-sharing.md)、[成本](execution-cost.md)）
2. 固定 block IDs 后，为什么两个 query 仍可能有不同有效 token 数？（[Support](support.md)）
3. Blelloch Work 少，为何小规模可能输给 Hillis–Steele 风格 Shuffle Scan？（[Scan](scan-cost.md)）
4. Router KL plateau 为什么不能说明 NTP 任务必然失败？（[Routing](routing-evidence.md)）
5. 从 P1 透明 Reference 的瓶颈迁移到 P3 Kernel，哪些参数必须测量才可判断实现性能？（[成本](execution-cost.md)、[GQA](gqa-sharing.md)、[Support](support.md)）

6. 即使 Index 权重、梯度和有效矩阵都变化，固定池的 KL 为什么仍可能不变？如何区分优化问题与函数表达边界？（[函数平台](optimizer-function-gap.md)）
7. 短程从 FULL 切到 SPARSE 后，为什么不能用 endpoint drift 判定 support flapping，或只拿 switch spike 选 schedule？（[切换动态](sparse-transition-dynamics.md)）
8. 有的 token target probability 上升、NLL 下降但 top-1 由对变错，是否必然是评估 bug？BF16 exact tie 又影响什么？（[NLL、Top-1 与 BF16](token-decision-boundaries.md)）

每题按 **事实正确性 / 来源可追踪 / 跨页关系 / 原始长文件打开数量 / 审稿成本** 比较 A（Archive+Review）与 B（Wiki）。无法实测的时间、检索量或人工审核负担明确记“未测”。

**增量维护记录**：见 [INGEST_LOG](INGEST_LOG.md)。历史材料的受控 ingest 已整理知识页，但真实 A/B 检索效率、GPU 追加资料、GPT/Codex 跨端交接均未实测。
