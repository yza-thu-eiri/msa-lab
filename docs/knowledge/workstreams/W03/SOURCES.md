# W03 · SOURCES｜P2-C04/C05 源文覆盖账本

> 只核对版本 `be0f2c8df17592b4a000fc71f8e7c85b79a5c282` 的原文。**文件存在 ≠ 全文已读 ≠ 本轮重跑历史试验。** W03 的写入仅在 `docs/knowledge/workstreams/W03/`。本次是启动后第一批内容证据提取与自验收，未修改已有课程原档。

## 本次直接读取的十二份必读文件

| 只读来源 | 本轮已读取范围 | 阅读状态 | 本任务使用方式 |
|---|---|---|---|
| `docs/learning/P2_C04_ROUTING_KL_DESIGN_TASK.md` | L1–383 | **已读** | teacher/student、同 support、梯度与设计/验收边界 |
| `docs/learning/P2_C05_WARMUP_SWITCH_RESUME_TASK.md` | L1–187 | **已读** | C05-A/B/C/D 全部合同与非目标 |
| `docs/course_context/courses/phase2/C04/findings.md` | L1–231 | **已读** | C03→C04 集成、gather、KL 数值与性能限制 |
| `docs/course_context/courses/phase2/C04/progress.md` | L1–146 | **已读** | 日期有序的实现与当时测试报告；区分各阶段 |
| `docs/course_context/courses/phase2/C04/task_plan.md` | L1–82 | **已读** | 计划是否完成与学习内容归属 |
| `docs/course_context/courses/phase2/C05/findings.md` | L1–165 | **已读** | 模式真值表、owner、状态生命周期 |
| `docs/course_context/courses/phase2/C05/progress.md` | L1–198 | **已读** | 早期未完成→B/C/D 的实际证据分阶段进展 |
| `docs/course_context/courses/phase2/C05/task_plan.md` | L1–43 | **已读** | A/B/C/D 完成与冻结、非目标 |
| `src/msa_lab/reference/routing_kl.py` | L1–304 | **已读** | 当前固定源码版本的 logits/teacher/student/KL |
| `src/msa_lab/training/engine.py` | L1–589（分段对照） | **已读** | 当前版本的 mode、loss 与 resume 调用路径；不得当作当时所有运行时源码 |
| `src/msa_lab/training/mode.py` | L1–42 | **已读** | 当前 `main_mode_for_step` 等 policy 函数 |
| `src/msa_lab/training/checkpoint.py` | L1–80 | **已读** | payload、load、model-only init 边界 |

## 重要原始定位

- [docs/learning/P2_C04_ROUTING_KL_DESIGN_TASK.md#L75](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C04_ROUTING_KL_DESIGN_TASK.md#L75)：teacher/student、GQA probability mean、forward KL、valid-row mean、双 detach。
- [docs/course_context/courses/phase2/C04/findings.md#L175](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C04/findings.md#L175)：接口决策——`token_support` 由上游产生；独立 Reference 不解释 `block_ids`。
- [docs/course_context/courses/phase2/C04/progress.md#L30](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C04/progress.md#L30)：历史手算 fixture、gradient/fault probes。
- [docs/course_context/courses/phase2/C04/findings.md#L199](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C04/findings.md#L199)：dense support、sort/materialization、重复 QK/softmax 性能债。
- [docs/course_context/courses/phase2/C05/findings.md#L49](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C05/findings.md#L49)：FULL/SPARSE × fixed IDs × KL × diagnostics 真值表。
- [docs/course_context/courses/phase2/C05/findings.md#L137](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C05/findings.md#L137)：safe-point checkpoint 的状态切面与恢复顺序。
- [docs/course_context/courses/phase2/C05/progress.md#L12](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C05/progress.md#L12)：三种 split 及历史测试读数与限度。
- [src/msa_lab/training/checkpoint.py#L13](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/training/checkpoint.py#L13)：`save_checkpoint`、`load_checkpoint`、`initialize_model_from_checkpoint` 分工。

## 仅作为必要旁证的控制资料

- `AGENTS.md`、`docs/course_context/CURRENT_STATE.md`、`docs/learning/COACHING_PROTOCOL.md`：读取当前 branch 规则与 Archive/Review 唯一 owner 的必要部分；它们不是个人长期记忆完成的证据。
- 本阶段还**没有逐章核对** P2 Phase Summary、全套 unit tests、历史 local `runs/`、历史 dirty patch、完整 GPT/Codex 会话原文，未将其登记为已读。

## 交付状态

- 选定核心机制的来源证据可用；首次主张提炼见 [CLAIMS](CLAIMS.md)。
- **source_coverage = PARTIAL**：该段为首次提交时状态；后续已补读全部 12 份必读 GitHub 源文，现存缺口在完整原始学习会话、历史本地 Codex 对话/运行产物以及更高层整体复习去重，而非这 12 份正文未读。

## 后续增量：学习对话、历史归档和受控测试来源

**补读的 GitHub 版本源**：

- `docs/learning/P2_C04_ROUTING_KL_DESIGN_TASK.md` L1–72，现已合计 **L1–383 全文已读**。
- `src/msa_lab/training/engine.py` L1–134、L554–589，之前中部各段已读，合计 **L1–589 全文已读**。但其当前版本较 C04/C05 历史运行阶段更新，不能反推运行时完整实现。
- `tests/test_routing_kl.py`、`tests/test_msa_routing_integration.py`、`tests/test_warmup_mode.py`、`tests/test_msa_warmup_integration.py`：本轮读取 test 函数名和其行号索引，抽看 `test_msa_routing_integration.py` L28–155 的 gradient / fixed support / `lambda=0` 反事实；**不等于本轮执行测试**。
- `tests/test_msa_exact_resume.py` L155–264：实际检查三个 `split_step=[1,2,3]`、model/optimizer/scheduler/state/RNG/data 的 equality 断言；本轮未执行 tests。

**已上传旧本地归档**：`02_PHASE_PACKETS_P2.zip` 内 `P2/05_P2-C04_KL_AND_OWNERSHIP.md`、`P2/06_P2-C05_WARMUP_AND_SWITCH.md`，版本 `1.5`（2026-07 批次）。它们是早期课程设计而非学习对话。尤其 C05 旧包写过保存 `mode`，而最终冻结合同明确 derived mode、不额外保存；已在 [对话/旧归档证据](HISTORICAL_CONVERSATION_AND_ARCHIVE.md) 并列保留两版，不使旧说法覆盖最终合同。

**已检索的项目对话线索**：2026-09-13 C04 teacher/reduction/KL、2026-09-16 C05 warmup 理解转折、2026-09-19 C05 closure。能够检索用户行为与日期摘要，但部分没有完整逐字消息链，按 `conversation-summary` 而非 `full-transcript-verified` 记录。详见 [HISTORICAL_CONVERSATION_AND_ARCHIVE](HISTORICAL_CONVERSATION_AND_ARCHIVE.md)。

**应由真正的本地 Codex 环境补查**：历史 Codex session、未推送 patch、当时独立 stdout/run manifest 等，不是当前 GitHub 缺失的已提交 tests。已生成 [LOCAL_CODEX_EXTRACTION_TASK](LOCAL_CODEX_EXTRACTION_TASK.md)。

## 更新后的覆盖结论

- **固定 GitHub 必读 12 文件：已逐段读完正文**（不等于所有历史本地 run 已验证）。
- **用户上传的 7 月旧课程两份：已读，且已区分版本**。
- **原始学习对话逐字链 / 本地 Codex 原始 session / 实验 raw artifact：PARTIAL 或 NOT_CHECKED**。
- 整体 W03 `source_coverage=PARTIAL`，因为历史用户学习事实与本地载体仍缺，不能谎报 COMPLETE。
