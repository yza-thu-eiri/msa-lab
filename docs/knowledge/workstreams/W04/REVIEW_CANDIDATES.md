# W04 · REVIEW_CANDIDATES：只增加必要的恢复路径

> **最终验收入口已更新**：请优先阅读 [W04 最终 Review](FINAL_REVIEW.md)。本页保留原派工版本的候选卡作为历史对照；新 Review 按 dispatch 将关键实验的现象、判别和边界串起来，仍不替代原始证据。


> **推荐保留唯一首选正文**：[MSA Router 调查阅读版](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/MSA_ROUTER_REVIEW_GUIDE.md#L66)（问题一：Router 到底有没有学会？）。它已完整解释训练接线、teacher 冻结、数据约束和 KL 平台。本文件只提出两个有增量的**诊断卡候选**和一个查账路径；不应作为第二篇 Router 综述直接发布。

## 候选卡 A · 换一个任务，先问“模型更新”和“函数改善”是不是同一件事

**恢复模型**：参数变化（gradient、optimizer group、weight distance）→ score/probability 的有效变化（`M_h=Wq_hᵀWk`、centered logits、JS）→ 每 row 指标 → aggregate objective。这四层分别回答不同问题。

历史实例：C06 R0/R1 的 Index 确实更新，R4 到后期 `M_h` 仍大幅变化，但固定 pool 的 row-KL 改善/恶化接近各半，整体 KL 近平台。**不能**将这些证据压缩成“优化器没有发挥作用”，也不能说参数变化必然意味着 Router 不断变好。

**使用时机**：GPU 性能/长序列实验若指标不进步，先区分 *parameter movement*、*functional output movement* 和 *target improvement*，再决定是继续调优化参数还是换模型/目标设计。

回查：[原文](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L292) · [原文](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/findings.md#L232)。

## 候选卡 B · 反事实实验必须守住“相同被测目标”

**恢复模型**：共同 checkpoint → 固定 teacher 和 pool → 每次只改一个决定性因素 → 用相同的全池 KL/评价数据比较 → 再进行功能消费者验证。

本章易错的四个反例：

- R3 同时重复固定 batch 且提高 LR 到 10×，只能证明在该组合下有局部 train/held-out 分离；**不能**据此认定高 LR 单独有效。
- R4 正式 matched 1× 应与 R3 在相同 32×128 fixed pool 上比较；其 0.2048 附近的平台没有被消除，虽然 1× 波动/末窗略优。
- R6 只训练 8×128，KL 到约 0.1135；与 32 条的 0.205 并非同一个被测目标，必须先在相同 8 条上重放基准。
- R8 保留完整 32 条池，仅改变每次 Adam update 使用的子组；普通 train KL 仅取样轮转的 D 组，不能代替定期重算的 full-pool KL。改变 optimizer step 数还要区分 pool passes。

**可迁移判断**：比较不同训练系统/Kernel 时，先列源状态、输入集合、dtype、评价边界、预算尺度，避免把不同条件下的数字拼成一个因果论证。

回查：[原文](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L169) · [原文](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L409)。

## 一条只读查账路径

问题来源／历史曲线：[原文](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/findings.md#L34) → R0–R8 名单与可用证据：[原文](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L1085) → 学习型短解释：[原文](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/MSA_ROUTER_REVIEW_GUIDE.md#L66)。

**不建议新增的内容**：又一份“Router 调查五条结论”复习正文、全部 run 数字逐项背诵表、未经原对话证实的“learner 现在已熟练掌握”描述。当前来源主要是 Findings/Progress/教学总结，并没有足够新的独立答题证据。

## 整合建议（只供 W90 选择，不在 W04 修改正式文档）

- 首选：现有 Router Review 原样保留，正式知识体系只添加候选卡 A/B 的机制**链接**。
- 若 W90 发现卡 A/B 与已存在正式 Wiki 完全重复，直接使用 Wiki 链接，**不再新增概念页**。
- R3 seed 差异只留在来源冲突台账，不进入日常记忆卡或被静默修正。
