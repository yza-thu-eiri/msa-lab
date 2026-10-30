# Routing-KL / Support / NTP 的证据层级

**核心命题（verified-test with limitations）**：Routing-KL、Coverage、support change、Main O/LSE、logits 与 NTP loss 观察的是不同层级；KL 不为零不自动等于语言任务失败。

P2 的 tiny model / transparent Reference 范围内，Router / selection / Main 语义及梯度归属有测试；单层短切换未观察到阻塞性病态，有限的两层对照未见广泛 support 级联。但**不能推断任意深度、长上下文或 production GPU 的表现**。

诊断时固定共同权重/数据，使用 FULL/SPARSE 或 FF/SF/FS/SS 对照，分开归因 support、表示改变和最终 NTP 后果。C06 的固定 checkpoint、83,616 sparse-active positions 中，Mass Loss 均值约 4.24%，logit 差异真实存在；但 token NLL gap 的大部分在零附近，top-1 改变 3,951 个，其正确性迁移是 1,175 个 correct→wrong 和 691 个 wrong→correct。**净 accuracy 不是扰动总次数**。

这些观察不能把 `Routing-KL≠0` 改写成 `任务肯定失败`，也不能反向写成 `稀疏误差不影响任务`。[为何 KL 可平台](optimizer-function-gap.md) 与 [为何训练可吸收部分误差](sparse-transition-dynamics.md) 是两种不同的判别问题。

**数值判定的反例**：C06 有 30 个 correct→wrong 但 NLL 改善、28 个 wrong→correct 但 NLL 恶化的 token；少量 margin 为 BF16 exact tie。它们的机制和适用范围见 [NLL 与 top-1](token-decision-boundaries.md)，不能用总体 accuracy 净变化替代全部分布分析。

**关联**：[Support 语义](support.md)，[执行成本](execution-cost.md)（改善任务质量不等于 kernel 快）。

**来源扩展**：[单层 token 功能证据](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L460)（`source-reported paired audit`，不是本次新实测）；[七案追溯索引](../../course_context/P2_ROUTER_INVESTIGATION_DECISION_INDEX.md)。

**来源**：[Gate P2 Handoff](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/GATE_P2/HANDOFF.md)（`verified-test`/已限定范围）；[Router Playbook](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md)（Archive）。