# W03 · QA｜第一批文档一致性自验收

> **检验对象是 W03 新资料对旧资料的忠实程度，而不是代码或历史实验的正确性。** 当前 W03 来自 W00，所有写入仅在本目录。

## 抽样范围与逐条结果

本次对 15 条 CLAIMS 中的 **12 组高价值主张**做原文对照（其中最后一组包含 C04/C05 两条实验结果）。覆盖数学定义、梯度、反例/盲区、数值、mode 临界点、exact-resume 范围。抽查状态如下：

| Claim | W03 整理文本的关键判断 | 冻结原文入口 | 结果 | 一致性检查说明 |
|---|---|---|---|---|
| W03-01 | C04 student = token-level logits on effective support, not Midx/BlockMax | [原文](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C04_ROUTING_KL_DESIGN_TASK.md#L75) | PASS | 保留了 student 监督对象与 selection block 排序的区别 |
| W03-02 | teacher = mean over G of per-head softmax(probability), not softmax(mean logits) | [原文](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C04_ROUTING_KL_DESIGN_TASK.md#L88) | PASS | 保留顺序与 GQA 聚合域，未改变 head 口径 |
| W03-03 | D_KL(P_teacher||P_idx); token sum then mean(valid rows), empty all rows scalar 0 | [原文](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C04_ROUTING_KL_DESIGN_TASK.md#L120) · [原文](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/reference/routing_kl.py#L260) | PASS | 未把 token count 作为二次归一化；空 row 合同有 Reference 原文 |
| W03-04 | teacher detach and x_attn detach have distinct gradient owners | [原文](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C04/findings.md#L175) · [原文](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C04/progress.md#L74) | PASS | 保留 controlled fault A/B 的历史来源性质，未声称重新执行 |
| W03-05 | fixed selected support bypasses selection but still computes Index Q/K for KL | [原文](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C04/findings.md#L175) | PASS | 没有混淆 support producer 与 Index student，未擅改 block IDs 解释 |
| W03-06 | selected-support KL cannot supervise omitted blocks; Reference is not production kernel | [原文](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C04_ROUTING_KL_DESIGN_TASK.md#L181) · [原文](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C04/findings.md#L199) | PASS | 保留两个明确的证据边界 |
| W03-07 | step==warmup first sparse, step is completed optimizer steps, mode derived | [原文](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C05/findings.md#L18) · [原文](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/training/mode.py#L4) | PASS | 没有把 phase、local counter 或 mode 字段错误升级为 authority |
| W03-08 | FULL normal KL no dynamic selection; FULL + fixed IDs invalid; diagnostics may calculate selection | [原文](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C05/findings.md#L49) | PASS | 避免将 diagnostics selection 描述为控制 FULL Main |
| W03-10 | historical W=2 trajectory full/full/sparse/sparse on same attention/module/parameters | [原文](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C05/progress.md#L51) | PASS | 明确 source-reported 与 test-local harness、并非 production trainer |
| W03-11 | safe-point exact resume state, restore ordering and three split positions | [原文](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C05/findings.md#L137) · [原文](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C05/progress.md#L12) | PASS | 限定同 one-layer 构造、非任意 crash / distributed correctness |
| W03-12 | initialize_model_from_checkpoint only loads model weights | [原文](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/training/checkpoint.py#L64) | PASS | 代码中确实不加载 optimizer/scheduler/RNG，且 docs 解释是新实验 |
| W03-13/14 | C04 9-focused/23-full and C05-D 3-splits/40-full after transient test environment failure | [原文](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C04/progress.md#L12) · [原文](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C05/progress.md#L12) | PASS | 保持日期与历史检测阶段，不能当成本轮执行 |

## 本批发现与必要边界

**未发现需要立即撤销的核心命题**。但以下两点需要在后续集成时继续注意：

1. **同一份 C05 Findings 中既有“当时 engine 是 Dense TinyCausalLM”的历史叙述，又有后来已实现的 mode 路径**；W03 没有把这套顺序改写成“生产 engine 当年已经完成完整 MSA 训练”。当前 SHA 的 `engine.py` 是之后持续演进的源码，不能作为 C05 当时每次执行代码的精确快照。
2. **证据等级**：历史 C04/C05 Progress 中的 `9 passed/23 passed`、`3 splits/40 passed` 是 source-reported；本次没有运行 tests、GPU 或重算数值。C05-D 的 transient opcode 错误仍被保留，没有被改写为“历史一直零故障”。

## 去重与可用性

- 直接比对现有 C04/C05 Task、Findings、Progress 的结构；`REVIEW_CANDIDATES.md` 只留三个 ownership 模型，不复写 CLI/test 记录和 API 教程。
- **尚未完成**与更高层完整 Phase2 Learning Review、全量 Learner Notes/历史对话的系统去重核验。因此这些内容目前仍是**候选**，不拥有正式章节 Review 的写入权。
- 没有从旧 Study Task 的 exit criteria 反推 learner 当前保持状态。

## 验收状态

- `material_quality = PASS`（**仅对已经抽样对照的主张和本批候选内容**）
- `source_coverage = PARTIAL`（见 [SOURCES](SOURCES.md)；尚有任务卡前段/engine 非关键段落和外部对话、原运行数据、旧综合 Review 的补审）
- `integration_status = NOT_REQUESTED`：不合并 `knowledge/dispatch-base`、`learn/phase3` 或已有 Wiki；最终由用户审查和 W90 决定。
- **STOP**：本批完成自审后停在 W03，等待用户决定是否继续补齐覆盖范围，再做最终验收。

## 分支差异检查

分支：`knowledge/w03-p2-training`；共同祖先：`f533c6411a0b5c4b16f5eac7087618a733769321`。变更允许路径为 `docs/knowledge/workstreams/W03/`，不触碰源码、测试、AGENTS、CURRENT_STATE、原始 C04/C05 文档。

[CLAIMS](CLAIMS.md) · [REVIEW_CANDIDATES](REVIEW_CANDIDATES.md)。

## 第二轮：补齐来源后的整合验收（2026-10-30）

本轮按用户要求，优先搜本项目历史对话与用户上传的归档，而**不是**扩大 GPU 测试。

| 验收项 | 对照情况 | 文档质量判断 |
|---|---|---|
| 12 份必读 GitHub 原文 | 已补读 C04 Task L1–72、engine L1–134/L554–589，至此 12 份必读源码/文档的正文均已读取 | **PASS**（范围为冻结 GitHub 文件） |
| C04/C05 当时学习过程 | 对话检索恢复 C04 teacher/reduction、GQA 概率均值、梯度讨论及 C05 warmup 先困惑再理解的过程；部分仅有摘要无原始完整消息 | **PASS with evidence-tier caveat**：仅当作个人复习线索，不升级为独立掌握 |
| 2026-07 旧课包与 2026-09 正式合同 | v1.5 旧包写“保存 mode/以 update step 或 tokens 触发”，定稿改为只保存 global_step+compatible warmup_steps，mode 为 derived | **PASS**：并列作为版本演进；不静默把旧设计合并进现行合同 |
| C04/C05 测试源是否缺失 | GitHub 已有 `tests/test_routing_kl.py`、`test_msa_routing_integration.py`、`test_warmup_mode.py`、`test_msa_warmup_integration.py`、`test_msa_exact_resume.py`，且检查了部分原断言 | **PASS**：无需 Codex 再提取同一份已提交测试文件；历史 stdout 仍未证实 |
| Codex 原会话/本地 runs | 此环境没有原始本地 Codex session 和全部历史运行输出；已写定向只读提取任务 | **PENDING**，不编造、不视为代码错误 |

**原文一致性结论**：现有 15 条源文主张与三个核心 ownership 复习模型，未发现需推翻的关键结论。新增“历史对话线索”和“旧课程 v1.5 差异”与最终 C05 实现**有意分层**，不把旧版写成今日合同。

**避免重复**：保留 3 张机制恢复卡为候选，未创建第二份 C04/C05 章节大教材，也未改原始 Findings/Progress。与项目内完整旧聊天的逐句对照仍缺，最终只能将 learner-specific 证据标 `summary-reported`。

**当前状态**：`material_quality=PASS (bounded source fidelity)`；`mandatory_Git_sources=COMPLETE`；`full_historical_dialogue=PARTIAL`；`local_Codex_runtime_artifacts=NOT_CHECKED`；`overall_source_coverage=PARTIAL`。**没有完成最终用户验收；不允许合并。**

**需交给用户直接查看**：三张候选复习卡是否真正值得保留、对个人难点的概括是否符合当时实际理解。其余原始技术历史无需用户逐篇重审，缺失的 Codex 原始证据交 [LOCAL_CODEX_EXTRACTION_TASK](LOCAL_CODEX_EXTRACTION_TASK.md)。

## 用户确认状态（2026-10-30）

用户明确反馈：**目前记不起 W03 的机制内容，需要进一步确定**。这不否定历史 C04/C05 的工程事实，也不允许将已有历史对话中的“当时理解”升级为“当前长期保持”。因此将 `learner_retention = UNCONFIRMED`、`user_acceptance = ON_HOLD`，保留已审文档候选与历史 Codex 补查清单，不进入 W90 staging。待自然复习或后续用户验收时再确认；**无需阻塞 W05 等独立工作包**。

## v2 技术复习手稿实际交付与独立验收

上一轮仅给出审查意见，并未形成新的 W03 手稿。现已在 `REVIEW_CANDIDATES.md` **实际重写** C04/C05 的技术复习稿，围绕三个核心问题组织：Routing-KL 如何定向更新 Index、FULL→SPARSE 如何由单一训练状态控制、exact resume 为什么需要完整状态与正确恢复顺序。

- [x] 与 C04 设计合同交叉核对：Main 每 Q head 先 softmax 再 GQA probability mean；student 为 selected-token Index logits 而非 Midx；同一个 effective support；forward KL 先 token 求和后 valid-row mean；梯度 `P_idx-P_teacher`；两个 detach 各司不同梯度阻断职责；selected-support blind spot 保留。
- [x] 与 C05 Findings/Progress 交叉核对：`global_step` 为 completed optimizer updates；阈值 step==warmup 首次 sparse；同 module 和 Main 参数；FULL 正常 KL 无 Top-k、FULL+fixed-block非法；C05 测试属于 one-layer harness，非已验证生产引擎。
- [x] 与 C05-D 合同交叉核对：Model-only initialize 与 exact resume 分开，恢复 model/optimizer/scheduler/scaler/TrainerState、RNG、data-generator 和兼容配置；恢复顺序、三种 safe-point split 和不覆盖 crash/distributed 的边界明确。
- [x] 正文保留机制必要公式与一幅逻辑性 gradient-flow 文本示意，其他概念用技术表达说明；避免未经定义的缩写速记，也不扩写成基础入门教材。
- [x] 旧 `CLAIMS.md` 和已核对来源账本未被改写；只改变候选 Review 的呈现。
- [ ] 用户尚未阅读此新版 W03 手稿，不能改变 `user_acceptance=ON_HOLD` 和 `learner_retention=UNCONFIRMED`。

**结论**：`material_quality=PASS (bounded source fidelity)` 保持，`review_readability=SELF_CHECKED`，`user_acceptance=ON_HOLD`，`source_coverage=PARTIAL (historical conversations/local runs)`，`integration=NO`。
