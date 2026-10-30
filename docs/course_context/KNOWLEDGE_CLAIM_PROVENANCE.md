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

## P2-C06/C07 逐案核对增量（2026-10-30）

这些十条是对 [七案决策导航](P2_ROUTER_INVESTIGATION_DECISION_INDEX.md) 的主张级补充；来源标签表示已读取对应章节的原始报告，而非本轮重新运行训练或查看本地 checkpoint。

| ID | 涉及阶段 | 主张 | 证据类别 | 原始报告段落 | 不可外推之处 |
|---|---|---|---|---|---|
| P2-11 | P2 C06 | 冻结 Main 仍然 KL 平台、Index 参数有更新；moving teacher 与 optimizer disconnect 都不是唯一解释 | source-reported controlled experiment | [Router Playbook #L109](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L109) | 不证明 Index 容量已充分或当下所有条件相同 |
| P2-12 | P2 C06 | 在 fixed32 batch 下局部拟合后聚合 KL 约 0.205，而有效矩阵继续变化；row 改善与恶化几近各半 | source-reported function audit | [Router Playbook #L292](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L292) | 不能将 didx=16 唯一锁定为容量瓶颈 |
| P2-13 | P2 C06 | 固定权重 BF16→FP32 replay 未显露大幅 KL 改善；不同于 FP32 重新训练 | source-reported precision control | [Router Playbook #L378](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L378) | 不能据此断言完整 FP32 训练无作用 |
| P2-14 | P2 C06 | batch8-only 可以降低自己的 KL，但同 fixed32 pool 的 rotating mb8 full-pool 均值仍约等于 batch32 | source-reported matched-pool control | [Router Playbook #L409](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L409) | 不同样本池上的训练 KL 不能直接比较 |
| P2-15 | P2 C06 | Mass Loss 与隐藏误差能传播到 centered logits，但逐 token NTP gap 由 logsumexp 与目标 logit 变化之差决定 | source-reported paired token audit | [Router Playbook #L467](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L467) | 限 83,616 positions 的单层同权重冻结观测 |
| P2-16 | P2 C06 | mass-Oracle 与 Router 94.45% nonlocal 块选择一致，并不等价于 NTP Oracle | source-reported constrained oracle test | [Router Playbook #L721](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L721) | Oracle 只优化 attention mass，不评估 V 方向与 task head |
| P2-17 | P2 C06 | forced-local 在 block boundary 有结构动机，但离线平均 Coverage/NTP 略差于 unforced | source-reported policy counterfactual | [Router Playbook #L795](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L795) | 单层、topk2、block16、冻结 FULL-trained 权重，不能外推部署策略 |
| P2-18 | P2 C06 | 真实100步 FULL/SPARSE 共享状态分叉，SPARSE-trained checkpoint 的同权重 execution gap 较小且 ABA 未放大 | source-reported resumed training | [Router Playbook #L860](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L860) | 短程、单 seed，不证明长期稀疏训练更优 |
| P2-19 | P2 C07 | FF/SF/FS/SS population replay 下 layer1 changed-support rows 仅0.228%–0.488%，但这是横截面不是恢复时序 | source-reported 28-batch population audit | [Router Playbook #L1010](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L1010) | tiny两层、7 checkpoint、BF16、有限 held-out；深层未知 |
| P2-20 | P2 C07 | 逐层切换的微小 quality delta 未抵偿相较同步 SS 的额外 Main work；FP32/BF16 混口径曾翻转排序 | source-reported schedule comparison | [Router Playbook #L972](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L972) | 只对当前 two-layer 和比较 horizon；非通用调度定律 |

## C06 token 异常 / C07 执行轨迹：新增来源主张（第三批）

| ID | 范围 | 源报告中的主张 | 证据级别 | 回查位置 | 本轮限制 |
|---|---|---|---|---|---|
| P2-21 | C06 cohort | 四类预冻结 cohort 的规模 A=2021/B=112/C=1175/D=691，分别区分大内部/小任务、小内部/大任务和双向 correctness flip | source-reported token cohort | [Playbook §16](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L573) | cohort允许少量重叠，不能将A/B因果归为唯一原因 |
| P2-22 | C06 odd flips | C 30例 NLL改善却从对变错；D 28例 NLL恶化却从错变对，概率排序与 target 的全分布 NLL 观察对象不同 | math + source-reported replay | [C06 Findings](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/findings.md#L481) | 某些零margin有BF16 tie，不推广所有预测翻转 |
| P2-23 | C06 artifacts | Playbook 69个链接中有32个 runs 相对路径远端未跟踪，且历史run manifest记录运行期dirty patch未完整保存 | artifact availability / historical report | [本次路径审计](P2_EXPERIMENT_ARTIFACT_AVAILABILITY.md) | 不是说运行没做，而是无法从远端原始文件独立复现 |
| P2-24 | C07 execution | C07 自动队列早期失败后已恢复，历史最后记录28/28个CUDA BF16 batch成功；population audit是冻结横截面而非同步恢复曲线 | source-reported run progression | [C07 Progress](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/progress.md#L216) | 本轮未重新读取原始JSON；不能把早期SIGILL误记成最终失败 |

## 仍需推进

- **C06 Router 调查**：已对主案 I–VII 的核心判别段落进行**分段阅读与主张提取**，且已补读 token cohort/odd flips、附录 R0–R8 账本；**raw runs、历史 dirty patch 和独立统计重算尚未完成**，不能标全量证据验证。
- **C07 两层统计**：已对当前模型的 7 checkpoint × 4 batch population 横截面、CPU FP32 batch1 probe 与训练 schedule 数据进行层次区分；真实本地 GPU checkpoint/运行日志仍未复验，深层外推仍开放。
- **P3-C01 个人卡点**：需要 GPT 原始对话的更多可核查片段，确认某些 Work/Span、SM/Warp、Scan 误解是否真的由 learner 纠正。
- **Wiki ingest**：把上表 ID 与机制页逐条对齐，区分 `math`、`source-reported observation`、`new device evidence`，不能用不完整引用或概念页之间的互相引用代替原始来源。
- **代码与运行证据**：只有在可读 git 源码/真实实验 stdout 或本地训练产物的情况下，才能完成更强的独立验证；文档核对阶段不能标为测试重新通过。

## 审阅与维护

优先按编号将新 claim 与既有内容合并，不要为了同一个主张新建多份平行复习笔记。若新证据反驳旧结论，增加明确的反例条件、来源和变更记录，而不是静默覆盖。
