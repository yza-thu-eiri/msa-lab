# 可检索主张与原始来源对照（首批 A02）

> 本文件是**来源级核查的第一批成果**，不是知识库全部主张。起点文档版本 `be0f2c8df17592b4a000fc71f8e7c85b79a5c282`，来源标签是**已有文档声称的证据类别**，不代表本轮重新执行了实验或逐条核验所有代码。不能由列出的正文结论推出 learner 现在能无提示复现。

| ID | 涉及阶段 | 可迁移主张 | 来源证据类别 | 来源 | 本轮边界 |
|---|---|---|---|---|---|
| P1-01 | P1 | Raw selected block IDs 并不直接等于当前 query 的 effective causal token support | math/contract | [PHASE1_SUMMARY.md](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/PHASE1_SUMMARY.md#L47) | 数学与 Reference 语义已归档；新 Kernel 不可跳过序列边界与 causal 交集 |
| P1-02 | P1 | Hq/Hkv 分组是逻辑共享；物理 K/V repeat/materialization 与 IO 实际收益是实现问题 | contract | [PHASE1_SUMMARY.md](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/PHASE1_SUMMARY.md#L45) | 不能由 group 比率直接推断 bandwidth 或 latency |
| P1-03 | P1 | 特定 A4000 FP32 tiny case 下 gathered Main 逻辑少算约 2.65 倍，透明 Reference 仍更慢 | device-observation (archived) | [PHASE1_SUMMARY.md](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/PHASE1_SUMMARY.md#L30) | 受设备、形状、透明 Python 实现限制；本轮未复测 |
| P2-01 | P2 C03 | Component 局部正确不自动推出 Module 集成正确；需明确 Parameter、Tensor、producer/consumer、fixed control | implementation design | [P2_C03_CLOSURE_AND_C04_BRIDGE.md](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C03_CLOSURE_AND_C04_BRIDGE.md#L36) | 模块设计复盘有完整历史记录，不是新的性能 Gate |
| P2-02 | P2 C04 | Routing KL 在相同 token support 上计算；P_teacher.detach 与 Index 入口的 x_attn.detach 所有权不同 | code-contract | [findings.md](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C04/findings.md#L89) | 当前文档说明 KL 更新 Index q/k、不能改 Main teacher 或上游 x_attn；本轮未重新验算梯度 |
| P2-03 | P2 C04 | torch.gather 需要明确 index 沿哪个轴提供每个标量元素的源位置；unsqueeze/expand 只处理广播坐标 | API-learning | [findings.md](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C04/findings.md#L117) | 有 learner mental model 记录；不自动判定今日 API 熟练 |
| P2-04 | P2 C05 | main_mode 的 FULL/SPARSE 决定 Main execution；固定 block IDs 不允许在 FULL 中被默默忽略 | interface-contract | [findings.md](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C05/findings.md#L46) | 区分技术状态合同与个人记忆状态 |
| P2-05 | P2 C05 | mode/switch authority 依据 TrainerState.global_step，非 attention 局部计数或额外 checkpoint mode 状态 | state-contract | [findings.md](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C05/findings.md#L21) | 来源是 chapter findings；真正 exact resume 证据归 Gate/实验 |
| P2-06 | P2 C07 | FF/SF/FS/SS 为同一双层 MSA 模型的 execution states，而非四个不同架构 | code-contract | [findings.md](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L53) | 关键设计纠正有 learner 原始讨论证据的章节记录 |
| P2-07 | P2 C07 | 判断分层切换策略应比较从共同 checkpoint 到最终 SS 收敛的累计成本，不只比较某个 step 的节省 | research-method | [findings.md](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L89) | 透明 Reference wall time 不代表未来 kernel；需要共同最终质量口径 |
| P2-08 | P2 C07 | 离线 timing oracle 可以用未来结果估最优；在线部署策略必须只用历史可用信息 | research-method | [findings.md](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L115) | 不能把 offline bound 与可在线实现的收益混称 |
| P2-09 | P2 Gate | P2 Gate 有 77 tests 与两层 population 观察，否定/支持结论仅限 tiny-model 和已冻结评估集合 | verified-test as reported | [HANDOFF.md](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/GATE_P2/HANDOFF.md#L12) | 本次只核对 Handoff 文档，未重跑测试或查看未 push 的 runs |
| P2-10 | P2 Gate | 深层/长上下文大模型泛化、GPU sparse kernel 加速仍未被 P2 Gate 证明 | explicit limitation | [HANDOFF.md](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/GATE_P2/HANDOFF.md#L35) | 应列入 P3/P4 的真实消费者和后续实测 |
| LEARN-01 | P1 Retrospective | 历史复盘记录 profiler 参数组合、arange/device metadata 仍不稳固，即使已经见过也不应默认熟练 | learner retrospective | [PHASE1_LEARNING_RETROSPECTIVE.md](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/PHASE1_LEARNING_RETROSPECTIVE.md#L79) | 只是历史学习回顾，不等于 2026-10-30 的延迟抽检结果 |
| P3-01 | P3 C01 | Hillis–Steele vs Blelloch 时间示例中的 Barrier/launch 等数字为教学假设，不是设备实测 | teaching-example | [02_S01_TO_S09_TEACHING_NOTES.md](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/phase3/C01_CS149_GUIDED/02_S01_TO_S09_TEACHING_NOTES.md) | S09/P3-C01 GPU Gate 未完成 |

## 仍需推进

- **C06 Router 调查**：重要文件 `ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md` 达数万字，必须按问题簇逐段提取“现象—竞争假设—判别实验—结论边界”，而不是从 Gate Handoff 摘几行就标记研究全归档。
- **C07 两层统计**：必须核对具体哪些结论来自 7 checkpoints × 4 batches、哪些来自历史单个 seed/run；不可从一次定性总结泛化全部训练策略。
- **P3-C01 个人卡点**：需要 GPT 原始对话的更多可核查片段，确认某些 Work/Span、SM/Warp、Scan 误解是否真的由 learner 纠正。
- **Wiki ingest**：把上表 ID 与机制页逐条对齐，区分 `math`、`source-reported observation`、`new device evidence`，不能用不完整引用或概念页之间的互相引用代替原始来源。
- **代码与运行证据**：只有在可读 git 源码/真实实验 stdout 或本地训练产物的情况下，才能完成更强的独立验证；文档核对阶段不能标为测试重新通过。

## 审阅与维护

优先按编号将新 claim 与既有内容合并，不要为了同一个主张新建多份平行复习笔记。若新证据反驳旧结论，增加明确的反例条件、来源和变更记录，而不是静默覆盖。
