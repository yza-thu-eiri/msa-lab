# Routing-KL / Support / NTP 的证据层级

**核心命题（verified-test with limitations）**：Routing-KL、Coverage、support change、Main O/LSE、logits 与 NTP loss 观察的是不同层级；KL 不为零不自动等于语言任务失败。

P2 的 tiny model / transparent Reference 范围内，Router / selection / Main 语义及梯度归属有测试；单层短切换未观察到阻塞性病态，有限的两层对照未见广泛 support 级联。但**不能推断任意深度、长上下文或 production GPU 的表现**。

诊断时固定共同权重/数据，使用 FULL/SPARSE 或 FF/SF/FS/SS 对照，分开归因 support、表示改变和最终 NTP 后果。

**关联**：[Support 语义](support.md)，[执行成本](execution-cost.md)（改善任务质量不等于 kernel 快）。

**来源**：[Gate P2 Handoff](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/GATE_P2/HANDOFF.md)（`verified-test`/已限定范围）；[Router Playbook](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md)（Archive）。