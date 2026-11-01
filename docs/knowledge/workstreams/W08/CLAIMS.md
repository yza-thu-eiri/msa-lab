# W08 · CLAIMS：个人学习事实候选与证据限制

> **这里的 claim 是“有记录的学习行为/困难”，不是算法正确性定理，更不是当前掌握度分数。** D = 可见原始用户消息片段；M = 历史对话检索概述；R = 仓库二次复盘；这些来源可相互支持但不可互相伪装。参见 [SOURCES](SOURCES.md)。

| ID | 历史学习事实 / 候选模型 | 来源及时间 | 类别 | 核心边界 |
|---|---|---|---|---|
| W08-01 | P1 用户曾主动回答 Hq=12、Hkv=3 对应每 KV head 4 个 Q heads，并讨论多 Q head 对共享 V 的梯度累加 | 2026-07-28 历史用户消息检索；[P1 Retrospective](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/PHASE1_LEARNING_RETROSPECTIVE.md#L6) | M+R | 证明当时局部参与推导，不说明今日可独立处理任意 grouped backward |
| W08-02 | P1 support 代码阶段询问 Tensor 程序如何逐行测试、broadcast/axis/dtype 如何看清，要求最小 debug 入口 | 2026-07-30 历史检索 | M | 真正阻塞可能是 Tensor→API 与调试方法，而不是 causal 数学 |
| W08-03 | P1 曾在较长间隔后要求重新借自己 GitHub 代码复习，并明确表示忘了很多 | 2026-08-26 历史检索 | M | 只说明当时出现保持/检索困难，不允许量化遗忘率 |
| W08-04 | P1 自述 C01–C03 较顺、C04 backward 显著更难；口头数学理解不保证能映射成代码；Profiler 是新领域 | 2026-08-30 历史反馈检索 + [Retrospective](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/PHASE1_LEARNING_RETROSPECTIVE.md#L45) | M+R | 教学与实现层面的历史障碍，不等于永远不会写代码 |
| W08-05 | P1 Dense backward 手推已发生；历史检索报告用户曾漏写 dV 的转置，随后通过核对 | 2026-09-02 历史用户/助手检索 | M | 未见完整手写推导，不能写“无提示全部公式已掌握” |
| W08-06 | P1 对 FLOPs 已经很熟，主动要求略过反复核算而转向 Data Movement、save/recompute；尝试自行判断 Q/K/V/S/P/O 的保留价值 | 2026-09-02–04 历史检索 + [P1 Retrospective](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/PHASE1_LEARNING_RETROSPECTIVE.md#L20) | M+R | 支持研究兴趣与当时思考，不能推出具体优化方案正确 |
| W08-07 | P1 Profiler 代码阶段希望只解释新增参数与新语法，而不是逐行重复自己已写的主体 | 2026-08-26 项目历史用户消息片段 | D | 这是教学粒度纠正，不是全部 Profiler 选项熟练的证据 |
| W08-08 | P2-C02 曾对是否在 top-k 过程直接处理 -inf 进行质询，并逐步形成 local=+inf、无效值检测、Nb sentinel、-1 尾部的算法 | 2026-09-03 项目历史用户消息片段；09-06 历史检索 | D+M | 可认定当场主动推导与修正，不认定跨周保持 |
| W08-09 | P2-C02 质疑冗余输入校验与由 AI 一手设计测试/检查的必要性 | 2026-09-03 项目历史用户消息片段 | D | 这是 Reference 设计取舍反馈，不是数学证明 |
| W08-10 | P2-C03 明确要求从全局“缝合/接通”的目标入手，而不是重讲自己已经编写的 gather/helper | 2026-09-07 项目历史用户消息片段 | D | 真正困难是上下游/架构消费者，不等于 C03 算法不会 |
| W08-11 | P2-C03 反复询问 class 内 Parameter、独立 module、单 function 一文件、block_ids/aux 的职责；明确希望自己学并写核心代码 | 2026-09-07 项目历史片段 + 历史用户消息检索；[C03 Closure](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C03_CLOSURE_AND_C04_BRIDGE.md#L65) | D+M+R | 证实真实设计摩擦；不把最终 Closure 中 AI 总结的完整设计当成用户独立答案 |
| W08-12 | P2-C04/05 的对话主题仍能定位，但仅凭“继续”“容易理解”等短片段不能推断 routing KL、训练 state 等完整长期掌握 | 2026-09-13/16 项目历史片段 | D | 证据不足；技术合同来源另属章内 Findings |
| W08-13 | P2-C07 把问题从 per-step 切换节省推进到共同 FF 起点、最终 SS convergence、累计成本，并要求 train/held-out 可对齐 | [C07 Findings](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L89) 与后期纠正 | R | 二次决策记录，不等于真实原句或严格理论证明 |
| W08-14 | P3-C01 学过 Work/Span，历史摘要记录 W=20、Span=10、4 processors 的理论下界讨论 | 2026-10-29 历史学习摘要 | M | 没有足够独立作答原文，不能标 S01 已长时掌握 |
| W08-15 | P3-C01 S08 Learner Notes 记录 warp shuffle、shared partial、barrier、Hillis–Steele/Blelloch down-sweep 的当场误区与纠正 | [P3 Learner Notes](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/phase3/C01_CS149_GUIDED/05_LEARNER_NOTES.md#L18) | R | 教学回顾，不是全 GPU kernel 独立实现、设备 benchmark 或跨周测验 |
| W08-16 | 2026-10-29 用户主动担心 AI 对话学得快但可能记得差，愿意接受“快速学+安排复习”，同时考虑离线推导 | 2026-10-29 项目历史用户消息片段 | D | 反映学习策略问题；没有真实记忆保持对照实验 |
| W08-17 | 用户明确要求笔记应记录真实错误和纠正，而非被 AI 预先讲义倒填学习事实；强调 Archive/Review 的不同职责 | 2026-10-29/30 项目历史与 [Coaching Protocol](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/COACHING_PROTOCOL.md#L40) | D+P | 对写作机制的约束，不等于技术能力证据 |
| W08-18 | W02 验收时用户将 C01–03 的主要学习体验概括为编码和代码转换工作，对历史难点抓取总体认可 | 2026-10-30 当前会话明确反馈 | D | 对 W02 材料的整体认可，不是对 19 条机制逐项无提示考试 |

## 特别不作结论

- 不把 P1 Retrospective 中 “Fluent” 标签当成 2026-10-30 的稳定能力测试；
- 不从 P2 Gate `77 passed` 推出用户能独立回忆每个 API、公式和实验；
- 不把 P3 S08 的完整技术讲解抄成“由 learner 独立说出”；
- 不把 7/30 天延迟保持、当前 P3 S09 GPU 实测、未 push Codex 会话等**不存在于可见证据的事实**写为通过。

## 主要复习需求

优先关心两类长期迁移：**(a) 数学/算法→Tensor/API/完整接口的转换**，以及 **(b) 单项技术概念→系统/硬件因果解释的迁移**。这两条由多次历史反馈支持；具体当前掌握仍需未来自然任务中的无提示输出验证。
