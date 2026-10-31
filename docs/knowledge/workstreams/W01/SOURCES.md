# W01 · Phase 1 来源覆盖账本

> 源文件版本全部锁定为 `learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282`。本包是**历史文档的整理一致性审计**，不是重新复现已冻结实验，也没有从私人 GPT/Codex 对话中逐条验证个人掌握情况。工作分支只写 `docs/knowledge/workstreams/W01/`。

## 必读材料及读取范围

| 编号 | 冻结文件 | 已获取/审阅范围（行号） | 在本包中的证据用途 | 状态 |
|---|---|---|---|---|
| S01 | [PHASE1_SUMMARY.md](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/PHASE1_SUMMARY.md) | 1–146 | P1 机制/证据/适用边界、迁移；不是 learner 延迟保持证明 | read |
| S02 | [PHASE1_LEARNING_RETROSPECTIVE.md](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/PHASE1_LEARNING_RETROSPECTIVE.md) | 1–154 | 学习困难、历史当场反馈、熟练度推断；原始对话并非本包来源 | read / retrospective-reported |
| S03 | [PYTORCH_PHASE1_NOTES.md](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/PYTORCH_PHASE1_NOTES.md) | 1–272 | 26 个 API 条目、重点八项、Tensor axis/ownership 锚点 | read |
| S04 | [PHASE1_CODE_TASKS.md](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/PHASE1_CODE_TASKS.md) | 1–159 | C01–C05 练习板与冻结逻辑；其 Current status 是历史阶段记录 | read |
| S05 | [P1_C01_SUPPORT_TASK.md](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P1_C01_SUPPORT_TASK.md) | 1–178 | raw block 元数据校验、可见 token 交集、empty support | read |
| S06 | [P1_C02_MASKED_DENSE_TASK.md](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P1_C02_MASKED_DENSE_TASK.md) | 1–234 | GQA masked-dense Oracle，shape/softmax/LSE/mask 与验收 | read |
| S07 | [P1_C03_GATHERED_REFERENCE_TASK.md](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P1_C03_GATHERED_REFERENCE_TASK.md) | 1–189 | selected-only gather、M ragged、O/LSE 语义等价与边界 | read |
| S08 | [P1_C04_NUMERICS_GRADIENTS_TASK.md](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P1_C04_NUMERICS_GRADIENTS_TASK.md) | 1–245 | fixed-selection backward、可选 grad_lse、scatter-add、数值证据 | read |
| S09 | [P1_C04_FREEZE.md](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/P1_C04_FREEZE.md) | 1–141 | 冻结的四份 Reference blob、测试清单与历史课程包 erratum | read |
| S10 | [P1_C05_FREEZE.md](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/P1_C05_FREEZE.md) | 1–81 | 冻结 C05 性能证据口径、计时工具边界与 raw trace 保存边界 | read |

读取说明：已获取上述十份完整文件内容；提炼和原文对照主要集中在与 W01 目标有关的核心段落（特别是各章 contract、正反例、Freeze 和 Retrospective）。`read` 表示文档可读取和本包完成了内容审阅，不代表其所有 assertion 与对应源码/原始对话/运行产物逐条重新验证。

## 资料的职责和优先级

- **阶段技术权威**：S01 [Phase 1 Summary](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/PHASE1_SUMMARY.md)、S09/S10 Freeze。这里已有整体正确性链和实验边界，**不新写第二份 Phase Summary**。
- **个人学习证据的历史报告**：S02 Retrospective。它根据当时对话把知识分 Fluent / Fragile / UNCERTAIN；本包只能复述它当时的判断，不能升级成 2026-10-30 的独立掌握证明。
- **机制和约束来源**：S05→S08 章节任务卡与 S04 练习板；用于追溯具体 shape、轴、非法输入处理、前向/反向合同和 deferred concerns。
- **API 定位**：S03 记录 PyTorch 语法到计算图的映射；复习时以最少的关键条目链接为主，不重写 API 清单。

## 已明确的历史版本差别（保留，不静默归一）

1. S09 P1-C04 Freeze 记录的是 **C05 尚未激活** 的时点；S10 P1-C05 Freeze 则记录 Phase 1 完整结束。两份状态是不同时间的历史快照，不是互相矛盾的新课程权威。
2. S09 明确指出历史归档 `P1/00_PHASE1_INDEX.md` 的“manual backward 当前不做”是过期句子；其修订解释是 **P1 包含 fixed-selection manual backward Reference，但不包含 production backward kernel**。原归档未在本包重写。
3. S04 的“Phase 2 尚未启动”是 P1 练习板冻结时的历史状态。动态进度仍由当前 `CURRENT_STATE.md` 负责；本工作包不修改它。
4. S10 所述 Chrome trace JSON **刻意未跟踪 Git**；本包没有重新访问当地 trace、设备日志或未 push checkpoint。

## 未做和无法从这些资料推出的事

- 未重新运行 50 acceptance / 13 debugger / 14 stable tests，没有生成任何新 CUDA Event 或 Profiler 数据。
- 没有对全部 frozen source blob hash 逐个做独立的当前 checkout 验证；仅保留 Freeze 文档中的原始记录。
- 没有逐字访问 P1-C01–C05 的全部历史用户聊天；S02 的 fluent/fragile 分类只能标 `retrospective-reported`。
- 没有验证跨周无提示恢复，也没有从 P1 的 Reference 性能推断 P3–P5 真正 kernel 的提升。

**W01 的完整性判定分两层**：十份必读 Git 文档已读取并列入索引；跨平台原始对话、GPU 原始运行与长期学习保持证据未覆盖，故**综合来源覆盖为 PARTIAL**，技术文档清点范围为 COMPLETE。


## 第二轮：历史学习对话来源审计（2026-10-30）

- 直接核对了冻结的 `PHASE1_LEARNING_RETROSPECTIVE.md` 与 P1 C04/C05 Freeze，明确历史自评：C01–C03 较顺利，C04 的主要摩擦在完整反向传播结构和公式→张量→代码，C05 的主要新负担在 Profiler 的使用及证据视图。
- 可恢复个人历史对话主题摘要中，出现 2026-08-02/08-26 的 C04 学习、08-28 的 C05/Dense baseline 代码阅读、08-30 的 Phase 1 自评。这些**仅是检索到的主题级线索，并非本轮取得原始聊天全文**，不能当作用户逐字原话。
- 当前 Project 文件/Library 中可定位旧的 P1-C04/C05 课程手册与 2026-08-29 的 benchmark 代码副本（含 Python 语法、Profiler 备注），但它们仍是**课程/代码资料，不是学员独立回答的原始对话**。
- 已将具体判断和证据等级写入 [HISTORY_DIALOGUE_AUDIT](HISTORY_DIALOGUE_AUDIT.md)；未来 Codex 回收只读任务在 [CODEX_LOCAL_P1_EXTRACTION_TASK](CODEX_LOCAL_P1_EXTRACTION_TASK.md)。这不改变此前十份固定 Git 来源的完整性判断，也不把对话覆盖从 PARTIAL 提升为 COMPLETE。
