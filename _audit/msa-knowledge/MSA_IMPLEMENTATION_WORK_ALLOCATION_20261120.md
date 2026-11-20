# MSA 最终整改 · 模型主责与工作包分配

状态：待 learner 批准实施。分工不是批准、不是新增课程/审计轮。唯一内容依据：[最终收敛核验与实施审批单](MSA_FINAL_CONVERGENCE_APPROVAL_20261120.md)（2de2bb9）及其引用的已收敛条款。当前目标为非代码整改；代码/GPU 不在本次范围。以实际审查贡献分工，非通用模型能力排名。原审计资料保留，不整体 merge。

## 角色

Gemini：教学交互机制、协议联动、文档去冗余及动态状态治理主责（它最早定位入口/粒度冲突、过期状态、默认预测与止损、后续全文的微观联动）。GPT：技术课程合同与研究候选、历史机制与正负证据恢复主责（实际完成 R1–R6 与 raw 复算、修正 GPU/归约/概率合同，追踪训练时钟和持久化，核 W08 十件同 blob）。FP16 属共同发现，GPT 整理完整技术债合同，Gemini 对照源码验收；本次不修 trainer。Codex：真实 checkout、应用 patch、静态/文件校验，非课程第二设计者。Learner 决定批准、拒绝、范围及删分支权。

## 工作包与唯一文件 owner

| ID | 主责 | 范围/正式文件 | 交付及通过条件 | 复核 |
|---|---|---|---|---|
| G1 · Wave0 教学内核 | Gemini | docs/learning/COACHING_PROTOCOL.md；docs/course_context/PROJECT_INSTRUCTIONS.md；docs/learning/CUDA_PERFORMANCE_INVESTIGATION_PLAYBOOK.md；docs/course_context/courses/phase3/C05/S01_START_CARD.md；docs/learning/phase3/C04_LEARNER_NOTES.md；docs/learning/KNOWLEDGE_RETENTION_MATRIX.md；若需 C04_S03_LEARNER_ERROR_REVIEW 的历史复习提示、learner profile 的最小指针，也归 G1 | 按最终13范围及互指联动，三档、已有机制深化、默认预测/止损、四行契约、主动变式/自然复核、去法务化、轻量第二导师。修编号、14A/3B、旧时长、F06证据边界；不追加新 Gate/固定时长、目标答案/任务。不改真实停点。给可应用 patch 与实际文件清单、短教学例场景检查 | GPT 查技术口径/核心自主权；不再全面审计 |
| P1 · Wave1 技术课程与研究合同 | GPT | docs/learning/AI_INFRA_CURRICULUM.md（含§7短指针，唯一 owner）；docs/learning/MSA_RESEARCH_CANDIDATES.md；docs/course_context/courses/phase2/C05/findings.md（D3 dated bug note）；如需要，现有技术交接/备课入口的最小互指应与其 owner 协调 | D1–D5：真实 integrated forward 完整链、含grad_lse 的split gradient、KL score/LSE精确重建、dispatch/position/Dv、分布式全局分母/ownership、CPT/K23 provenance、R 保留；P5 原件恢复指针；FP16 bug及成功/attempt/event/ckpt双入口/兼容/退出合同，首次实际启用前解决。总纲保持短，不提前写远期实现、不开新 Gate、不改源码 | Gemini 查编号、必修/可选、冗余及 FP16 原文消费者 |
| P2 · Wave1 历史知识与工程证据恢复 | GPT | docs/course_context/courses/phase2/GATE_P2/HANDOFF.md；docs/learning/phase3/C01_CS149_GUIDED/{05_LEARNER_NOTES,06_CHAPTER_REVIEW}.md；docs/course_context/courses/phase3/C01/HANDOFF.md；docs/course_context/courses/phase3/C04/HANDOFF.md；根 findings.md/progress.md 及迁入 C01 的目标；docs/archive/chatgpt-project/2026-07-26/README.md | D6 个人 retrospective、真实正负证据与辅助边界；dated 备份/旧时态；六组复算/原始路径按需链接而非堆数字；根历史无损归位并修链；四 W07/W08 链统一 371e5ff；三代语义/原件路径索引保持 archive only。真实证据等级不升，长期 owner 不依赖 audit。核所有被移动和引用的路径，若实际全树发现跨 G1/G2/P1 文件引用，交所属 owner 小 patch 或串行合入后定点修复，不并行覆盖同文件 | Gemini 查历史时态、可达性、重复及是否冒出第二权威；不重算全历史 |
| G2 · Wave1 热状态和历史文档治理 | Gemini | docs/course_context/CURRENT_STATE.md（唯一 owner）；docs/TINY_ROUTING_TASK_SPEC_DRAFT.md；docs/PLANNED_API_MIGRATIONS.md；docs/learning/TASK_REPORT_TEMPLATE.md；docs/course_context/PHASE1_SUMMARY.md；实际存在的两份 consolidation plan（以正式树精确路径为准） | STATE YAML 原字节/active/权限不变，C04流水折叠、10-29 死端口删、0.1× decay 290k/无final/非安全停止留必要指针；仅有未来消费价值且无 owner 的独特事实保留/迁移。旧草案 dated 历史头注，合成诊断研究价值不删，冻结 P1 原机制/Gate 不改，未证旧 checklist 不称已完成；报告模板先标历史，删除需引用/保留判断 | GPT 查独特技术事实、真实证据不丢、R与冻结合同不变 |
| V · Wave2/最终机械验收 | 本地 Codex（learner授权） | 真实正式 checkout；非新增课程 owner | 最新HEAD与dirty保护，按批准范围应用 patch、git diff --check、文件/锚点/全树引用检查、YAML bytes比较、src/tests/runs/raw零变化、真实提交及回读；旧ZIP外层SHA、CRC、独立解压13成员SHA。检查 audit 无依赖、W08 旧8 commits/分支引用与371e5ff可达，不自行删任何ref。删除另授权；学员可不等清理继续学习 | GPT 汇总技术与证据验收，Gemini 可核对控制面；learner 决定删除 |

## 执行顺序

G1 优先；批准且验收后即可用新协议继续 C05，不必等待其他包。P1 与 P2 可以先独立起草，G2 在 P2 证据/链接落点明确后完成 STATE，避免删掉未迁移的唯一事实。实际应用顺序 G1→P1/P2→G2→V（P1/P2 无交叉文件可并行起草，提交建议串行）。Wave0、Wave1 分开提交；Wave1 可内部按包小提交以方便回滚，不整体合并审计分支。每位都从最新正式 HEAD rebase/按上下文核差，不读旧行号直接覆盖。

如果 Gemini 无法直接写私库或生成可执行 Git 提交，仍由 Gemini 负责最终文案和逐文件 patch，交本地 Codex 机械应用；不要因此改成 GPT 重写其教学方案。GPT 同理，实际 Git 操作遵循 learner 的仓库与本地状态。一个正式文件仅一个主责编写；复核者提具体可验证缺陷，由 owner 修，不重复设计、不给新理论审计题。每包只需变更文件/实际 diff、明确保留项、未证边界、相关验收结果及 commit（若尚未应用标 draft）。模型不自动互发任务，不宣称另一个模型/本地已执行。

## 最小发令口径

给 Gemini：以 2de2bb9 最终收敛审批单和本分工单为准，主责 G1 和 G2；先 G1，按实际原文交付精确可应用的 docs-only patch 并核对新旧互动规则。G2 在 P2 实际落点确认后完成；不改 GPT 所属技术总纲/研究/历史证据文件，不新增课程/审计，不执行 GPU/改代码/删分支。继承已批准的范围，不另自行修改课程合同。

给 GPT：以同一审批单与本分工单为准，主责 P1/P2，优先技术合同与历史证据正式落地；使用收敛意见覆盖旧 R6 冲突，给出最小 docs-only patch 和实际证据引用；对 G1/G2 做一次定点交叉验收，不重复重写。FP16 仅文档，不修 trainer；不改变 active。

给 Codex：按 learner 明确批准的各包 patch，核实目前本地分支/dirty/远端 HEAD，避免覆盖用户本地工作；串行应用并验收。Wave2 验证后回报实际结果和删除建议；未另获批准不删除、不运行 GPU、不修改 src 或测试。未批准时只准备 patch/列验收步骤。

审批入口仍为 LEARNER_APPROVAL；本分工只组织实施。任何真实执行结果均需实际验收，原证据未核项不升级。
