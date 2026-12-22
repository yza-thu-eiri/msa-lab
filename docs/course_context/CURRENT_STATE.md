# Current MSA Course State

```yaml
project: MSA-based AI Systems learning
repository: yza-thu-eiri/msa-lab
learning_branch: learn/phase3
hardware_target: RTX A4000 16GB / SM86
additional_hardware: shared dual RTX A6000 backend verified; per-run availability/topology preflight required
active_phase: P3
active_chapter: P3-C05
active_task: docs/course_context/courses/phase3/C05/S04_START_CARD.md
active_planning: docs/course_context/courses/phase3/C05/
current_checkpoint: 2026-11-30 S04 active；首轮 Prefetch count 1–8 correctness/parity、真实编译/资源、hot benchmark 与 NCU 证据已保留；宏观 W/L/A 及动态 opcode 差异已建立，微观归因暂停。按 S04 Start Card 当前续学停点继续：transpose 带支架、High 物理机制及 MMA/operand 账本共同推导已完成，2026-12-01 练习 E3 第一张表经指导填完，E3 第1问已讲解未独立复算；learner 暂停休息，下一步逐题补齐题意/全部计算前提再继续 E3-E6、自主设计审查及定向证据；新增实际变体须明确确认；learner 已确认 count=0 非法，Host 校验源码已核对，拒绝负例待实测；S05/C05 Gate/C06 未激活。
status: p3_c05_s04_active
prepared_next_chapter: null
p1_gate: complete_and_frozen
p2_c01: complete
p2_c02: complete
p2_c03: complete
p2_c04: complete
p2_c05: complete
p2_c06_a: complete_and_frozen
p2_c06_b1: complete_and_frozen
p2_c06_b2: characterization_complete_b2_5_evidence_frozen
p2_c06_b2_5: complete_and_frozen
p2_c06_c: analysis_closed_evidence_preserved
p2_c06_d: complete_and_reviewed
p2_c06_e1: optional_stress_probe_not_gate
p2_c06: complete_evidence_preserved
p2_c07: complete_and_evidence_preserved
p2_gate: complete_and_reviewed
p3_c01: complete_and_reviewed
p3_c02: complete_and_reviewed
p3_c03: complete_and_reviewed
p3_c04: complete_and_reviewed
forward_half: closed
flashattention_algorithm_bridge: complete_initial
```

本文件是动态学习状态的唯一真源，只保留当前入口、权限边界、冻结结论和稳定交接指针；逐轮实验、学习过程与历史时态由各章 Handoff / Notes / findings / progress 保存。课程批准不等于 Chapter 完成。

## 2026-12-22 · 项目分工

[MSA2_Ampere](https://github.com/yza-thu-eiri/MSA2_Ampere) 承接新的 SM86 前向实现与性能研究。本库保留 MSA1 学习现场，暂停常规推进。上方 active 字段表示本课程内的续学位置。S04 仍未完成，保留原始实验、未决问题和 Gate 状态。

需要解释 Q 外提、预取、寄存器或布局时，可回查 C05 的原始条件和证据。主动恢复本课程时从 S04 卡片的 E3 独立复算接续。新算子在新库建立独立基线，旧数据仅作假设来源。

## 当前入口与权限

- 2026-11-30：learner 批准将专业设计方法上升为贯穿能力，按现有 COACHING_PROTOCOL 执行入口、Teaching Progression 与 Architecture-to-Code 前置设计审查落实；总纲目标和当前 Start Card 同步。既有课程顺序、TASK/Gate 不变；无源码修改/代跑授权或新阶段激活。

- 2026-11-18：P3-C04 经 learner 完成七阶段复盘并明确确认 Gate PASS；冻结入口为 [C04 Handoff](courses/phase3/C04/HANDOFF.md) 与 [C04 Learner Notes](../learning/phase3/C04_LEARNER_NOTES.md)。
- 2026-11-19：C05-S00 备课完成，learner 随后授权启动 C05-S01；该单元于 2026-11-23 应 learner 要求完成教学/纸面设计收尾，见 [S01 Review](courses/phase3/C05/S01_REVIEW.md)。2026-11-23 learner 明确要求进入 S02，当时读 [C05 TASK](courses/phase3/C05/TASK.md)、[S02 Start Card](courses/phase3/C05/S02_START_CARD.md) 和本章 planning。
- S02 由 learner 自主组织独立 C05 Gluon 实现、正确性、Q Operand 双变体与 GQA 较低复用可行对照；保持 C04/reference 冻结，不扩成完整 Gluon/CuTe 课程。本轮进入 S02 只授权调整学习文档/状态，不等于授权导师修改 learner-owned Kernel 或代跑 GPU。
- 2026-11-23：S02 代码与固定 Fixture 的 correctness/TTGIR/PTX/resource 复核已形成 [S02 Review](courses/phase3/C05/S02_REVIEW.md)；导师提供 Gluon Baseline，learner 实施 Q Hoisting/Low-Reuse 修改并亲自运行归档。新 SASS/真实性能和正式 Chapter Gate 仍待后续。此处为 S02 单元停点，不等于批准或启动 S03。
- 2026-11-23：learner 已在独立对话明确授权正式启动 S03，并授权教学文档与动态状态维护。当前入口为 [S03 Start Card](courses/phase3/C05/S03_START_CARD.md)；按真实 Q Hoisting / GQA High-Low 的编译与资源证据，先教动态执行成本与时延关系，再由 learner 主导测量设计、运行、原始输出初判和因果归因。本次无 Kernel 修改、GPU/Profiler 代跑或新性能结论，不提前激活 S04/S05、C05 Gate 或 C06。

- 2026-11-28：S03 / Milestone A 正式关闭，保留 Q Hoisted High；工程证据及自主探索与辅助边界见 [S03 Review](courses/phase3/C05/S03_REVIEW.md)。Learner 明确授权 S04 启动与文档状态维护；当前 [S04 Start Card](courses/phase3/C05/S04_START_CARD.md)，从已确认 K-only 纸面设计进入 learner 自主实现拆解，不重讲。无源码修改或代跑授权；首轮新性能待证，后续深度按证据和学习价值决定，预审候选不公开。S05/C05 Gate/C06 未激活。

- 2026-11-30：learner 明确要求纠正教学深度并准备续学；现有性能调查成果及未证边界已汇总至 [findings](courses/phase3/C05/findings.md) / [progress](courses/phase3/C05/progress.md)。当前仍为 S04；原逐指令桥接教案已被同日 learner 确认的执行改革替代，唯一有效入口为 [S04 Start Card](courses/phase3/C05/S04_START_CARD.md) 的三环节路径（正向小例→High 迁移→工程收口）。本次仅更新文档与教学入口，不回滚 S04、不将提前采集的性能证据解释为 S05 激活。无新实验或 Kernel 修改，教学效果待验证。

## 正式路线与恢复边界

- 正式顺序是 `P3-C05 -> C06 -> P3 Gate -> P4 Inference & State Management -> P5 Full Algorithm Execution & Training -> P6 Execution Systems & Runtime -> P7 Distributed Systems & Co-design`。唯一课程 authority 为 [AI Infra Curriculum](../learning/AI_INFRA_CURRICULUM.md)；[Long-term Roadmap](../learning/LONG_TERM_ROADMAP.md) 只导航，旧编号不用于激活新任务。
- 正式模型回访 R 不取消：P3-C06 后先测完整 train/eval 成本，可承受则执行；否则在 P5-C02 GPU backward 可用后于 P5-C03 完成。公平六模式和成本合同见 [P2 -> P3 Plan](../learning/P2_TRAINING_TO_P3_PLAN.md)。
- 共享双 A6000 只证明过登录与设备可见；每次实验仍必须重新检查环境、占用、P2P/NVLink 拓扑和本轮计量边界。

## 已冻结结论与证据边界

| 范围 | 冻结结论 / 稳定 owner |
|---|---|
| P1 | support、masked/gathered Main 与 fixed-selection backward 已冻结；透明 Reference 是 correctness Oracle，不是性能实现。见 [P1 Summary](PHASE1_SUMMARY.md)。 |
| P2 | C01-C07 与 Gate 已关闭；Index/Selection/Main、routing KL detach/ownership、FULL/SPARSE mode、one-layer exact resume 和两层 interaction 证据的真实范围见 [P2 Gate Handoff](courses/phase2/GATE_P2/HANDOFF.md) 与 [Router 调查笔记](../learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md)。 |
| P3-C01 | Work/Span、GPU 层级、Reduction/Scan、Fusion 与计量边界已关闭；原根目录历史记录已无损归位至 [C01 findings](courses/phase3/C01/findings.md) / [progress](courses/phase3/C01/progress.md)，结论见 [C01 Handoff](courses/phase3/C01/HANDOFF.md)。 |
| P3-C02/C03 | Dense FA2 Forward、Index/Selection GPU 正确性与定向编译/性能证据已完成复核；见 [C02 Handoff](courses/phase3/C02/HANDOFF.md) 与 [C03 Handoff](courses/phase3/C03/HANDOFF.md)。 |
| P3-C04 | learner-owned group-fused Sparse Main、真实 C03 producer/full-support 对照、六组规模/稀疏度基准及 NCU/IR/SASS 复盘已 Gate PASS；只限当时测试合同，未验证结构性优化、训练集成或 GPU backward。见 [C04 Handoff](courses/phase3/C04/HANDOFF.md)。 |

必须保留的历史限定：

- P2 Gate 的 `77 passed`、单层/两层实验和已归档文档只证明其各自合同，不升级为多层、长上下文、production 性能或跨周独立掌握证据。C06 没有启动原计划的 `+900`，相关项只能按 [C06 条件性重开入口](courses/phase2/C06/task_plan.md) 恢复。
- 历史 `0.1x decay` run 最后周期 checkpoint 为 step 290000，日志后续到 291740，没有 final checkpoint，退出原因未确认；它不是正常安全停止，不能把日志末步当作已保存 anchor。正式指针见 [P2 Gate Handoff](courses/phase2/GATE_P2/HANDOFF.md)。
- 历史 P2 非 checkpoint 运行日志、weights/checkpoint 和远程备份边界以 P2 Handoff 与 Git 实际跟踪为准；`.pt/.pth` 仍是排除的本地产物，未推送/未回读不得称为已备份。
- C04 六配置 Joint/Dense 数据是 hot same-address CUDA Graph replay，不是 cold request 或 train step。S04 E/F 已在固定正式树跟踪，但 R4 当时实读的是两组 `stdout_stderr.log`，其余成员仅 tree-only，未逐件复验内容/哈希。N1024 首次 native exit139 根因未知；R1 语义正确，R3 首答两处错误，learner 自报看错并要求放行，未独立复验，R4 次日无提示正确，三者都不是跨周稳定保持证据。不在本文件复制数值/路径，统一回查 [C04 Handoff](courses/phase3/C04/HANDOFF.md)。

## 冻结、读取与交接

默认只读 correctness Oracle：

```text
src/msa_lab/contracts/support.py
src/msa_lab/reference/masked_dense.py
src/msa_lab/reference/gathered_sparse.py
src/msa_lab/reference/gathered_sparse_backward.py
```

- `semantic freeze != permanent implementation freeze`：后续性能路径应新建 mature execution path 并用 parity 证明等价，不回写污染透明 Oracle。P2-C01–C05 已完成语义不因新路线重开；P2-C06/C07 历史 planning 已冻结。
- 正常读取顺序：`AGENTS.md -> CURRENT_STATE.md -> COACHING_PROTOCOL.md -> active task -> 真实消费者`。复杂工作再读 active planning；长期偏好只在需要时读 learner profile，不预加载未来 task/acceptance。
- 历史单层交接入口为 [P2 C06 Handoff](courses/phase2/C06/HANDOFF.md)；Phase 2 总交接为 [P2 Gate Handoff](courses/phase2/GATE_P2/HANDOFF.md)。P3 已关闭章节只从各自 Handoff 恢复，不把历史 task card 当当前执行指令。
- Chapter 完成状态以适用 Gate 的真实 evidence 与 learner 确认为准；下一章按正式顺序准备、经 learner 明确授权启动。未验证或环境阻塞的验收项不得标 PASS；远端备份边界见上文。
