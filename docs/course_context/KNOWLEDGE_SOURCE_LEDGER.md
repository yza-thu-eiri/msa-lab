# 全仓 Markdown 来源覆盖账本（第一阶段：结构盘点）

> 2026-10-30 自动从整理分支 Git Tree 建立。**覆盖状态是“路径已清点 / 内容未系统核验”**，并非逐文件深读完成。此表不是课程表和学习进度状态，不能据此声称个人已掌握。开发源码、运行产物的证据需要后续单独盘点。
>
> Source branch: `chore/gpt-codex-knowledge-rebuild`。单一课程进度 authority 仍是 `docs/course_context/CURRENT_STATE.md`。

## 量化口径

- 清点对象：Git Tree 中所有被追踪的 `.md` 文件（包含第三方工具说明和非课程材料）。共 **111** 份。
- 分类层级：`Role` = 当前应承担的用途，`Priority` = **后续提取优先级**，不是当前完成状态。
- 处理状态：所有行现在为 `Indexed`；只有后来记录“来源全文已读 / 事实已抽取 / 交叉证据已核对 / 复习入口已验收”才算真正推进。
- Markdown 文件之外的 `src/`、`tests/`、`benchmarks/`、本地未 push 的 `runs/`、GPT/Codex 会话和原始课程 ZIP **未计入此张表**；它们另行追踪，不允许误认为已覆盖。

## 职责数量

| Role | Count |
|---|---:|
| Chapter contract | 17 |
| Curriculum/reference | 17 |
| Other | 15 |
| Wiki seed | 8 |
| Tooling instructions | 7 |
| Course context | 6 |
| P3 curriculum | 6 |
| Code-specific policy | 6 |
| Reasoning Archive | 5 |
| Experiment/event Archive | 5 |
| Migration control | 5 |
| Learner Review | 4 |
| Chapter/Phase handoff | 3 |
| Codex policy | 2 |
| API learning Archive/Review | 2 |
| Dynamic authority | 1 |
| Teaching protocol | 1 |
| Deep investigation Archive | 1 |

## 每份来源的覆盖定位

| 来源路径 | 大小 KiB | 应属层级 | 提取优先级 | 当前进度 |
|---|---:|---|---|---|
| `.agents/skills/academic-researcher/SKILL.md` | 8.2 | Tooling instructions | C (exclude from knowledge extraction) | Indexed；未全面核验 |
| `.agents/skills/planning-with-files/references/examples.md` | 4.3 | Tooling instructions | C (exclude from knowledge extraction) | Indexed；未全面核验 |
| `.agents/skills/planning-with-files/references/reference.md` | 7.9 | Tooling instructions | C (exclude from knowledge extraction) | Indexed；未全面核验 |
| `.agents/skills/planning-with-files/SKILL.md` | 6.5 | Tooling instructions | C (exclude from knowledge extraction) | Indexed；未全面核验 |
| `.agents/skills/planning-with-files/templates/findings.md` | 3.5 | Tooling instructions | C (exclude from knowledge extraction) | Indexed；未全面核验 |
| `.agents/skills/planning-with-files/templates/progress.md` | 3.9 | Tooling instructions | C (exclude from knowledge extraction) | Indexed；未全面核验 |
| `.agents/skills/planning-with-files/templates/task_plan.md` | 4.5 | Tooling instructions | C (exclude from knowledge extraction) | Indexed；未全面核验 |
| `AGENTS.md` | 12.1 | Codex policy | C (role audit only) | Indexed；未全面核验 |
| `docs/A4000_KERNEL_SCOPE_BUDGET_DRAFT.md` | 1.6 | Other | C (role audit only) | Indexed；未全面核验 |
| `docs/course_context/CODE_OWNERSHIP_AND_REPLACEMENT_PLAN.md` | 5.4 | Course context | C (role audit only) | Indexed；未全面核验 |
| `docs/course_context/courses/phase2/C04/findings.md` | 7.1 | Reasoning Archive | A (large evidence source) | Indexed；未全面核验 |
| `docs/course_context/courses/phase2/C04/progress.md` | 6.5 | Experiment/event Archive | A (large evidence source) | Indexed；未全面核验 |
| `docs/course_context/courses/phase2/C04/task_plan.md` | 3.4 | Chapter contract | A (large evidence source) | Indexed；未全面核验 |
| `docs/course_context/courses/phase2/C05/findings.md` | 6.7 | Reasoning Archive | B (source-level review) | Indexed；未全面核验 |
| `docs/course_context/courses/phase2/C05/progress.md` | 8.7 | Experiment/event Archive | B (source-level review) | Indexed；未全面核验 |
| `docs/course_context/courses/phase2/C05/task_plan.md` | 1.6 | Chapter contract | C (role audit only) | Indexed；未全面核验 |
| `docs/course_context/courses/phase2/C06/AI_INFRA_CURRICULUM_REVIEW.md` | 0.5 | Course context | A (large evidence source) | Indexed；未全面核验 |
| `docs/course_context/courses/phase2/C06/findings.md` | 56.2 | Reasoning Archive | A (large evidence source) | Read+Extracted（历史文档全文；raw runs 未独立复验） |
| `docs/course_context/courses/phase2/C06/HANDOFF.md` | 4.7 | Chapter/Phase handoff | A (large evidence source) | Indexed；未全面核验 |
| `docs/course_context/courses/phase2/C06/progress.md` | 53.3 | Experiment/event Archive | A (large evidence source) | Indexed；未全面核验 |
| `docs/course_context/courses/phase2/C06/task_plan.md` | 31.4 | Chapter contract | A (large evidence source) | Indexed；未全面核验 |
| `docs/course_context/courses/phase2/C07/findings.md` | 32.8 | Reasoning Archive | A (large evidence source) | Read+Extracted（历史文档全文；raw runs 未独立复验） |
| `docs/course_context/courses/phase2/C07/progress.md` | 21.1 | Experiment/event Archive | A (large evidence source) | Read+Extracted（历史文档全文；raw runs 未独立复验） |
| `docs/course_context/courses/phase2/C07/task_plan.md` | 9.1 | Chapter contract | A (large evidence source) | Indexed；未全面核验 |
| `docs/course_context/courses/phase2/GATE_P2/findings.md` | 4.1 | Reasoning Archive | B (source-level review) | Indexed；未全面核验 |
| `docs/course_context/courses/phase2/GATE_P2/HANDOFF.md` | 4.5 | Chapter/Phase handoff | A (study synthesis) | Indexed；未全面核验 |
| `docs/course_context/courses/phase2/GATE_P2/progress.md` | 3.7 | Experiment/event Archive | B (source-level review) | Indexed；未全面核验 |
| `docs/course_context/courses/phase2/GATE_P2/task_plan.md` | 2.4 | Chapter contract | C (role audit only) | Indexed；未全面核验 |
| `docs/course_context/courses/phase3/C01/TASK.md` | 2.9 | Chapter contract | C (role audit only) | Indexed；未全面核验 |
| `docs/course_context/CURRENT_STATE.md` | 8.8 | Dynamic authority | C (role audit only) | Indexed；未全面核验 |
| `docs/course_context/DOCUMENTATION_CONSOLIDATION_PLAN.md` | 20.9 | Migration control | C (role audit only) | Indexed；未全面核验 |
| `docs/course_context/GPT_CODEX_HANDOFF.md` | 3.5 | Migration control | C (role audit only) | Indexed；未全面核验 |
| `docs/course_context/GPT_CODEX_KNOWLEDGE_CONSOLIDATION_PLAN.md` | 14.1 | Migration control | C (role audit only) | Indexed；未全面核验 |
| `docs/course_context/GPT_CODEX_KNOWLEDGE_REBUILD_STATUS.md` | 5.0 | Migration control | C (role audit only) | Indexed；未全面核验 |
| `docs/course_context/KNOWLEDGE_FILE_AUDIT.md` | 4.3 | Migration control | C (role audit only) | Indexed；未全面核验 |
| `docs/course_context/LEARNER_CURRICULUM_PROFILE.md` | 17.6 | Course context | C (role audit only) | Indexed；未全面核验 |
| `docs/course_context/P1_C04_FREEZE.md` | 4.0 | Course context | C (role audit only) | Indexed；未全面核验 |
| `docs/course_context/P1_C05_FREEZE.md` | 3.8 | Course context | C (role audit only) | Indexed；未全面核验 |
| `docs/course_context/P2_LEARNING_REVIEW.md` | 3.4 | Learner Review | A (study synthesis) | Indexed；未全面核验 |
| `docs/course_context/PHASE1_LEARNING_RETROSPECTIVE.md` | 12.2 | Learner Review | A (study synthesis) | Indexed；未全面核验 |
| `docs/course_context/PHASE1_SUMMARY.md` | 7.3 | Chapter/Phase handoff | A (study synthesis) | Indexed；未全面核验 |
| `docs/course_context/PHASE2_LEARNING_RETROSPECTIVE.md` | 3.4 | Learner Review | A (study synthesis) | Indexed；未全面核验 |
| `docs/course_context/WORKSPACE_BOOTSTRAP.md` | 5.3 | Course context | C (role audit only) | Indexed；未全面核验 |
| `docs/HYBRID_TRAINING_CONTRACT_DRAFT.md` | 1.5 | Other | C (role audit only) | Indexed；未全面核验 |
| `docs/knowledge/pilot/EVALUATION.md` | 1.2 | Wiki seed | C (role audit only) | Indexed；未全面核验 |
| `docs/knowledge/pilot/execution-cost.md` | 1.4 | Wiki seed | C (role audit only) | Indexed；未全面核验 |
| `docs/knowledge/pilot/gqa-sharing.md` | 0.9 | Wiki seed | C (role audit only) | Indexed；未全面核验 |
| `docs/knowledge/pilot/README.md` | 1.4 | Wiki seed | C (role audit only) | Indexed；未全面核验 |
| `docs/knowledge/pilot/routing-evidence.md` | 1.2 | Wiki seed | C (role audit only) | Indexed；未全面核验 |
| `docs/knowledge/pilot/scan-cost.md` | 1.2 | Wiki seed | C (role audit only) | Indexed；未全面核验 |
| `docs/knowledge/pilot/SCHEMA.md` | 1.2 | Wiki seed | C (role audit only) | Indexed；未全面核验 |
| `docs/knowledge/pilot/support.md` | 1.1 | Wiki seed | C (role audit only) | Indexed；未全面核验 |
| `docs/learning/AI_INFRA_CURRICULUM.md` | 29.3 | Curriculum/reference | C (role audit only) | Indexed；未全面核验 |
| `docs/learning/COACHING_PROTOCOL.md` | 17.8 | Teaching protocol | C (role audit only) | Indexed；未全面核验 |
| `docs/learning/FLASHATTENTION_ALGORITHM_BRIDGE.md` | 8.0 | Curriculum/reference | C (role audit only) | Indexed；未全面核验 |
| `docs/learning/FOUNDATION_DENSE_SOURCE_DIFF_LEDGER.md` | 8.1 | Curriculum/reference | C (role audit only) | Indexed；未全面核验 |
| `docs/learning/FOUNDATION_DENSE_SOURCE_READING_GUIDE.md` | 7.8 | Curriculum/reference | C (role audit only) | Indexed；未全面核验 |
| `docs/learning/FOUNDATION_INTERLUDE_DENSE_REBUILD_TASK.md` | 8.7 | Chapter contract | C (role audit only) | Indexed；未全面核验 |
| `docs/learning/hints/P1_C01_HINTS.md` | 2.2 | Curriculum/reference | C (role audit only) | Indexed；未全面核验 |
| `docs/learning/hints/P1_C02_HINTS.md` | 2.0 | Curriculum/reference | C (role audit only) | Indexed；未全面核验 |
| `docs/learning/hints/P1_C03_HINTS.md` | 1.9 | Curriculum/reference | C (role audit only) | Indexed；未全面核验 |
| `docs/learning/hints/P1_C04_HINTS.md` | 2.5 | Curriculum/reference | C (role audit only) | Indexed；未全面核验 |
| `docs/learning/KNOWLEDGE_RETENTION_MATRIX.md` | 11.3 | Curriculum/reference | C (role audit only) | Indexed；未全面核验 |
| `docs/learning/LONG_TERM_ROADMAP.md` | 2.2 | Curriculum/reference | C (role audit only) | Indexed；未全面核验 |
| `docs/learning/MSA_ROUTER_REVIEW_GUIDE.md` | 15.3 | Curriculum/reference | C (role audit only) | Indexed；未全面核验 |
| `docs/learning/P1_C01_SUPPORT_TASK.md` | 4.3 | Chapter contract | C (role audit only) | Indexed；未全面核验 |
| `docs/learning/P1_C02_MASKED_DENSE_TASK.md` | 7.0 | Chapter contract | C (role audit only) | Indexed；未全面核验 |
| `docs/learning/P1_C03_GATHERED_REFERENCE_TASK.md` | 5.0 | Chapter contract | C (role audit only) | Indexed；未全面核验 |
| `docs/learning/P1_C04_NUMERICS_GRADIENTS_TASK.md` | 7.9 | Chapter contract | C (role audit only) | Indexed；未全面核验 |
| `docs/learning/P2_C01_INDEX_BLOCKMAX_TASK.md` | 8.6 | Chapter contract | C (role audit only) | Indexed；未全面核验 |
| `docs/learning/P2_C02_SELECTION_DESIGN_TASK.md` | 5.1 | Chapter contract | C (role audit only) | Indexed；未全面核验 |
| `docs/learning/P2_C03_CLOSURE_AND_C04_BRIDGE.md` | 19.6 | Curriculum/reference | C (role audit only) | Indexed；未全面核验 |
| `docs/learning/P2_C04_ROUTING_KL_DESIGN_TASK.md` | 9.7 | Chapter contract | C (role audit only) | Indexed；未全面核验 |
| `docs/learning/P2_C05_WARMUP_SWITCH_RESUME_TASK.md` | 6.7 | Chapter contract | C (role audit only) | Indexed；未全面核验 |
| `docs/learning/P2_C06_TINY_ROUTING_TRAINING_TASK.md` | 13.3 | Chapter contract | C (role audit only) | Indexed；未全面核验 |
| `docs/learning/P2_C07_TWO_LAYER_INTERACTION_TASK.md` | 7.1 | Chapter contract | C (role audit only) | Indexed；未全面核验 |
| `docs/learning/P2_TRAINING_TO_P3_PLAN.md` | 11.3 | Curriculum/reference | C (role audit only) | Indexed；未全面核验 |
| `docs/learning/PHASE1_CODE_TASKS.md` | 6.0 | Curriculum/reference | C (role audit only) | Indexed；未全面核验 |
| `docs/learning/PHASE2_CODE_TASKS.md` | 13.8 | Curriculum/reference | C (role audit only) | Indexed；未全面核验 |
| `docs/learning/phase3/C01_CS149_GUIDED/00_GUIDED_STUDY_INDEX.md` | 3.1 | P3 curriculum | A (study synthesis) | Indexed；未全面核验 |
| `docs/learning/phase3/C01_CS149_GUIDED/01_CS149_ALL_18_LECTURES_MAP.md` | 1.9 | P3 curriculum | A (study synthesis) | Indexed；未全面核验 |
| `docs/learning/phase3/C01_CS149_GUIDED/02_S01_TO_S09_TEACHING_NOTES.md` | 32.3 | P3 curriculum | A (study synthesis) | Indexed；未全面核验 |
| `docs/learning/phase3/C01_CS149_GUIDED/03_QUESTION_BANK_AND_CHECKPOINTS.md` | 4.8 | P3 curriculum | A (study synthesis) | Indexed；未全面核验 |
| `docs/learning/phase3/C01_CS149_GUIDED/04_S01_FULL_LESSON.md` | 5.0 | P3 curriculum | A (study synthesis) | Indexed；未全面核验 |
| `docs/learning/phase3/C01_CS149_GUIDED/05_LEARNER_NOTES.md` | 4.2 | Learner Review | A (study synthesis) | Indexed；未全面核验 |
| `docs/learning/phase3/C01_CS149_GUIDED/06_S08_DISCUSSION_ARCHIVE.md` | 5.7 | P3 curriculum | A (study synthesis) | Indexed；未全面核验 |
| `docs/learning/PYTEST_DEBUG_WORKFLOW.md` | 4.8 | Curriculum/reference | C (role audit only) | Indexed；未全面核验 |
| `docs/learning/PYTORCH_PHASE1_NOTES.md` | 8.6 | API learning Archive/Review | A (study synthesis) | Indexed；未全面核验 |
| `docs/learning/PYTORCH_PHASE2_NOTES.md` | 9.5 | API learning Archive/Review | A (study synthesis) | Indexed；未全面核验 |
| `docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md` | 84.0 | Deep investigation Archive | A (large evidence source) | Indexed；未全面核验 |
| `docs/learning/TASK_REPORT_TEMPLATE.md` | 1.1 | Curriculum/reference | C (role audit only) | Indexed；未全面核验 |
| `docs/OFFICIAL_SOURCE_SNAPSHOT.md` | 1.3 | Other | C (role audit only) | Indexed；未全面核验 |
| `docs/PLANNED_API_MIGRATIONS.md` | 0.6 | Other | C (role audit only) | Indexed；未全面核验 |
| `docs/SCALE_READINESS_CORE_APPENDIX.md` | 0.9 | Other | C (role audit only) | Indexed；未全面核验 |
| `docs/SEED_DECISION.md` | 2.2 | Other | C (role audit only) | Indexed；未全面核验 |
| `docs/SEED_V0_2_CHANGES.md` | 0.6 | Other | C (role audit only) | Indexed；未全面核验 |
| `docs/SEED_VALIDATION.md` | 1.1 | Other | C (role audit only) | Indexed；未全面核验 |
| `docs/TINY_ROUTING_TASK_SPEC_DRAFT.md` | 1.6 | Other | C (role audit only) | Indexed；未全面核验 |
| `evidence/p1_c05_gpu_facts.md` | 4.3 | Other | C (role audit only) | Indexed；未全面核验 |
| `evidence/profiler_traces/README.md` | 0.5 | Other | C (role audit only) | Indexed；未全面核验 |
| `evidence/seed_adoption_a4000.md` | 1.1 | Other | C (role audit only) | Indexed；未全面核验 |
| `learning_scratch/README.md` | 1.1 | Other | C (role audit only) | Indexed；未全面核验 |
| `learning_transfer/README.md` | 0.4 | Other | C (role audit only) | Indexed；未全面核验 |
| `README.md` | 4.3 | Other | C (role audit only) | Indexed；未全面核验 |
| `src/msa_lab/backward/README.md` | 0.2 | Code-specific policy | C (exclude from knowledge extraction) | Indexed；未全面核验 |
| `src/msa_lab/contracts/README.md` | 0.5 | Code-specific policy | C (exclude from knowledge extraction) | Indexed；未全面核验 |
| `src/msa_lab/integration/README.md` | 0.2 | Code-specific policy | C (exclude from knowledge extraction) | Indexed；未全面核验 |
| `src/msa_lab/kernels/README.md` | 0.2 | Code-specific policy | C (exclude from knowledge extraction) | Indexed；未全面核验 |
| `src/msa_lab/reference/AGENTS.md` | 2.3 | Codex policy | C (role audit only) | Indexed；未全面核验 |
| `src/msa_lab/reference/README.md` | 1.6 | Code-specific policy | C (exclude from knowledge extraction) | Indexed；未全面核验 |
| `src/msa_lab/sparse_metadata/README.md` | 0.1 | Code-specific policy | C (exclude from knowledge extraction) | Indexed；未全面核验 |

## 升级完成状态的标准

- `Indexed`：知道文件存在；**不能**声称已经读过。
- `Read`：实际逐段读取内容，列明主要 claim 和范围。
- `Extracted`：抽取可重复利用的知识、个人卡点、工程决策与未证事项，附路径/章节来源。
- `Verified`：与独立代码、测试、实验或原始对话对照，排除从教案倒填学习状态。
- `Published`：已归入 Archive/Review/Wiki，并在统一入口导航中有可用路径；经过链接/重复/范围检查。

**验收规则**：关键源没有逐项 `Read/Extracted/Verified`，不得标记历史知识整改完成。对第三方技能/纯工具协议保持 `Excluded` 即可，不要求抽象为学员知识。

## 第二批：P2-C06/C07 来源分段深读记录（2026-10-30）

> 这属于 **Selected sections read + extracted**，不是整份来源 `Read/Verified`。全局表保持 `Indexed`，直到全部正文、附录、相关产物真正核验，才升级文件级状态。

| 来源 | 本轮实际阅读并核对的区段 | 已提取产物 | 尚未覆盖 |
|---|---|---|---|
| `docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md` | L25–93（总案/假设）、L109–345（I–II/函数审计）、L339–450（III）、L460–573（IV）、L721–845（V）、L860–930（VI）、L945–1062（VII） | [七案索引](P2_ROUTER_INVESTIGATION_DECISION_INDEX.md)、[主张来源账本](KNOWLEDGE_CLAIM_PROVENANCE.md)、P2 Review、Wiki | L94–108 入口注释、L574–720 cohort/odd flips 细节、L1063–1269 附录与运行账本等尚未逐段核查 |
| `docs/course_context/courses/phase2/C07/findings.md` | L53–137（用户决策纠正）、L166–315（路径/初始化/实验合同）、L330–402（动态、后期 population） | [七案索引](P2_ROUTER_INVESTIGATION_DECISION_INDEX.md)、Wiki 新页 `sparse-transition-dynamics` | 中间局部实施证据并未全部与运行产物交叉验证 |
| `docs/course_context/courses/phase2/C06/findings.md` | 本轮以目录审计为主，关键结论对照 Router Playbook | 未标全篇正文已读 | 全文按阶段逐段核对、与 C06 `progress.md` 和实验文件双向链接 |
| `docs/course_context/courses/phase2/C06/progress.md` | 目录/阶段/证据入口审计 | 尚未完成 run command 级核验 | 各次实际运行命令、stderr、run hash、未推送产物 |
| `docs/course_context/courses/phase2/C07/progress.md` | 目录/阶段/证据入口审计 | 尚未完成完整实验级核验 | 运行命令与原始 checkpoint 复查 |

已审查的**来源文档声称之实验结果**与本轮独立验证必须区分：本轮没有重跑 GPU、训练或访问 Codex 本地 runs。图表旁的原始数值由文档本身提供，不能声称重新复现。

### 这批最应进入长期复习的机制（不是所有数据）

1. `optimizer gradient/parameter movement` 不能替代函数输出层的 KL 优化证据。
2. `Mass Loss → hidden/logit delta → target NLL` 是非等价的证据链；NLL 的差还取决于 target logit 和 logsumexp 变化。
3. `mass-Oracle`、`forced-local` 和 `NTP policy optimum` 各自使用不同目标，不能混为同一最优。
4. 同权重 `execution gap` 与训练后的 adaptation 需要跨 checkpoint 且对每个 checkpoint 再作同权重比较。
5. endpoint support churn、相邻 transition、ABA、BF16 tie 分别回答不同稳定性问题。
6. 训练 schedule 要比较同质量下累计成本，CPU/GPU 不同精度的微小 ranking 不能混用。

## 第三批：C06 token 异常与工件风险（2026-10-30）

本批是**选定段落已读 / 结论已抽取 / 原始 runs 未检验**，不把 111 个 Markdown 的 `Indexed` 整表改成 `Verified`。

| 已阅读来源 | 本轮实际阅读的范围与确认 | 剩余缺口 |
|---|---|---|
| `ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md` | L573–720：4 个 cohort、58 个 odd correctness/NLL 反例与 BF16 tie；L1063–1269：模型/实验边界、R0–R8、32 个 runs 引用、写作/证据合同 | 原始 runs/CSV/checkpoints 未取得，统计数值只交叉核对文档 |
| `C06/findings.md` | L462–530：cohort 阈值、odd flips、mass-Oracle；与 Playbook 双向核对 | C06 其余章节尚未完整逐段审查 |
| `C06/progress.md` | L580–797：token cohort/odd-flip 执行、SIGSEGV/重试、C06-D 真实分叉与 5-step trajectory、learner closure | 历史原始 stdout/run_manifest 还需在真正的本地环境检查 |
| `C07/progress.md` | L84–160、L160–275：双层迁移、测试的失败与恢复、自动队列、精度差异、population 28/28 完成 | 缺少本地完整 checkpoint、queue JSON 与 raw population result |
| `MSA_ROUTER_REVIEW_GUIDE.md` | 已检查完整 261 行，确认其已是成熟 C06/C07 精炼阅读版 | 无需另建竞争的主题正文；本次新增的七案索引只定位证据 |

[实验工件可访问性审计](P2_EXPERIMENT_ARTIFACT_AVAILABILITY.md) 已核对 Router 查账版 69 个 Markdown 链接：33 个 tracked、32 个 `runs/` 不在 Git Tree、4 个外部参考。**“未远程跟踪”不等于“本地损坏”或“当时实验未做”。** 历史 runs 使用过未保存完整 patch 的 dirty worktree，属于可复现性缺口。

本批新形成的跨章节知识对象是 [token NLL / top-1 / BF16 边界](../knowledge/pilot/token-decision-boundaries.md)。它引用原始实验材料，而非从一般教材反推 learner 的理解状态。

## 第四批小阶段：C06-B2/B2.5 的源码合同核查（2026-10-30）

- **实际读过**：`C06/findings.md` L34–269；`C06/progress.md` L247–420；源码 `model/msa_attention.py` L115–255、`reference/routing_kl.py` L214–303、`training/engine.py` L135–225/L238–416/L482–555、`training/eval.py` L106–191、`training/parameter_groups.py` L9–34、`training/mode.py` L1–42。
- **产出**：[七案决策索引中的 B2/B2.5 源码合同验收段](P2_ROUTER_INVESTIGATION_DECISION_INDEX.md)，对照六项训练/评估/初始化合同与源报告。该链接应随 Markdown 标题变更复核。
- **当前状态**：选定段落 `Read+Cross-checked (source contract)`；**不是**整个 C06 `Verified`。历史训练指标、GPU 复现、raw runs 和 learner 保持均未复验。本阶段停止等待验收，不自动推进其他章节。

## 第四批：C06/C07 章节全文与源码合同交叉审阅（2026-10-30）

- **全文已读、结论已抽取**：`C06/findings.md` L1–726；`C07/findings.md` L1–402；`C07/progress.md` L1–275。上方对应三行由 `Indexed` 升为 `Read+Extracted`，**没有升为 `Verified`**：真实 checkpoint、raw metrics、日志与原运行时 dirty patch 当前不在远端可核验。
- **C06 layer-position 对照**：比对 C06 Findings L293–384 与 Progress L515–545（其余合适文段），发现 layer0 与 layer1 matched FULL-only 训练的 KL 轨迹显著不同；layer1 的 GQA 同组 Q heads 更异质。形成 [层位置与 teacher 混合 Wiki](../knowledge/pilot/layer-position-teacher-mixture.md)；这是合理机制假说，不是唯一归因。
- **C07 源码只读对照**：阅读 `prepare_c06_d_switch.py`、`prepare_c07_dual_anchor.py`、`prepare_c07_mode_branches.py`、`analyze_c07_schedules.py`、`aggregate_c07_interaction_audits.py`、`run_c07_postanalysis_queue.py`、`run_manifest.py`。核对 mode switch 的状态 exact 断言、同 horizon 成本分析、28 批任务的计划执行路径；记录运行 manifest 和聚合独立校验的差距，见 [C07 复现合同审计](C07_SOURCE_CODE_EVIDENCE_AUDIT.md)。
- **未完成**：C06 Progress L1–488 的逐段全文核验、历史 `runs/` 实际存在性与 checkpoint/hash、任何新 GPU 执行；不把本批源码阅读写成生产代码通过或完整实验复现。
