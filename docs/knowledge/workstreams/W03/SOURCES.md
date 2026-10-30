# W03 · SOURCES｜P2-C04/C05 源文覆盖账本

> 只核对版本 `be0f2c8df17592b4a000fc71f8e7c85b79a5c282` 的原文。**文件存在 ≠ 全文已读 ≠ 本轮重跑历史试验。** W03 的写入仅在 `docs/knowledge/workstreams/W03/`。本次是启动后第一批内容证据提取与自验收，未修改已有课程原档。

## 本次直接读取的十二份必读文件

| 只读来源 | 本轮已读取范围 | 阅读状态 | 本任务使用方式 |
|---|---|---|---|
| `docs/learning/P2_C04_ROUTING_KL_DESIGN_TASK.md` | L73–383 | **部分已读**；L1–72 待补 | teacher/student、同 support、梯度与设计/验收边界 |
| `docs/learning/P2_C05_WARMUP_SWITCH_RESUME_TASK.md` | L1–187 | **已读** | C05-A/B/C/D 全部合同与非目标 |
| `docs/course_context/courses/phase2/C04/findings.md` | L1–231 | **已读** | C03→C04 集成、gather、KL 数值与性能限制 |
| `docs/course_context/courses/phase2/C04/progress.md` | L1–146 | **已读** | 日期有序的实现与当时测试报告；区分各阶段 |
| `docs/course_context/courses/phase2/C04/task_plan.md` | L1–82 | **已读** | 计划是否完成与学习内容归属 |
| `docs/course_context/courses/phase2/C05/findings.md` | L1–165 | **已读** | 模式真值表、owner、状态生命周期 |
| `docs/course_context/courses/phase2/C05/progress.md` | L1–198 | **已读** | 早期未完成→B/C/D 的实际证据分阶段进展 |
| `docs/course_context/courses/phase2/C05/task_plan.md` | L1–43 | **已读** | A/B/C/D 完成与冻结、非目标 |
| `src/msa_lab/reference/routing_kl.py` | L1–304 | **已读** | 当前固定源码版本的 logits/teacher/student/KL |
| `src/msa_lab/training/engine.py` | L135–553 的选定连续片段（L135–220、218–333、330–390、390–487、487–553） | **部分已读**；其余上下文未全面审查 | 当前版本的 mode、loss 与 resume 调用路径；不得当作当时所有运行时源码 |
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
- **source_coverage = PARTIAL**：所有 12 个必读文件已定位并至少读取与主要命题有关的片段，存在未完整读取的任务卡/engine 段落与未核对的旧总结、tests/原始运行产物。此状态不影响对明确范围内的文本进行原文一致性验收。
