# Wiki 对照评价：预注册问题

> A = 现有 Archive+Review；B = 本试点 Wiki。以下是评价设计，不是已经做完的用户实验。

1. 数学 GQA sharing 为什么不保证 HBM IO 减半？（[GQA](gqa-sharing.md)、[成本](execution-cost.md)）
2. 固定 block IDs 后，为什么两个 query 仍可能有不同有效 token 数？（[Support](support.md)）
3. Blelloch Work 少，为何小规模可能输给 Hillis–Steele 风格 Shuffle Scan？（[Scan](scan-cost.md)）
4. Router KL plateau 为什么不能说明 NTP 任务必然失败？（[Routing](routing-evidence.md)）
5. 从 P1 透明 Reference 的瓶颈迁移到 P3 Kernel，哪些参数必须测量才可判断实现性能？（[成本](execution-cost.md)、[GQA](gqa-sharing.md)、[Support](support.md)）

每题按 **事实正确性 / 来源可追踪 / 跨页关系 / 原始长文件打开数量 / 审稿成本** 比较 A 与 B。无法实测的时间或负担明确写“未测”。

后续再以一次真实 S09 Profiler 结果做 incremental ingest，检查是否修订旧成本页、是否产生错误泛化。

**当前状态**：种子页面已创建，真实跨端试验和 GPU 数据还未执行，不得声称已经证明 Wiki 收益。
6. 即使 Index 权重、梯度和有效矩阵都变化，固定池的 KL 为什么仍可能不变？提出可以区分优化问题与函数表达边界的证据路径。（[函数平台](optimizer-function-gap.md)）
7. 同一模型短程从 FULL 切到 SPARSE 后，为什么不能只拿 endpoint drift 判定 support flapping，或只拿某次 switch spike 选 schedule？（[动态切换](sparse-transition-dynamics.md)）

**增量维护记录**：见 [INGEST_LOG](INGEST_LOG.md)。历史材料的追加已做概念链接和来源边界检查；A/B 问答速度和 GPT/Codex 实际交接仍未实测。
