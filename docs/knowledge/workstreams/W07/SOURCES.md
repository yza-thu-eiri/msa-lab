# W07 · P3-C01 来源账本

> 读取日期：2026-10-30。冻结历史版本：`learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282`。本任务只对照**整理文本和原档是否一致**，不更新课程进度，也不替 S09/GPU Gate 补造证据。

## 八份规定的必读来源

| 编号 | 资料 | 本次读取范围 | 文档的职责 | 状态 |
|---|---|---|---|---|
| S01 | [00_GUIDED_STUDY_INDEX.md](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/phase3/C01_CS149_GUIDED/00_GUIDED_STUDY_INDEX.md) | L1–44 | 稳定单元顺序、职责分工；不是动态进度 | 读取并对照 |
| S02 | [01_CS149_ALL_18_LECTURES_MAP.md](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/phase3/C01_CS149_GUIDED/01_CS149_ALL_18_LECTURES_MAP.md) | L1–27 | Stanford L01–L18 主题归属；L10–L18 不属本章硬门槛 | 读取并对照 |
| S03 | [02_S01_TO_S09_TEACHING_NOTES.md](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/phase3/C01_CS149_GUIDED/02_S01_TO_S09_TEACHING_NOTES.md) | L1–353 | 全部九节讲义；来源包含课堂假设，不代表全部完成 | 读取并对照 |
| S04 | [03_QUESTION_BANK_AND_CHECKPOINTS.md](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/phase3/C01_CS149_GUIDED/03_QUESTION_BANK_AND_CHECKPOINTS.md) | L1–61 | Gate A/B/C 预设题目；没有 learner 已回答数据 | 读取并对照 |
| S05 | [04_S01_FULL_LESSON.md](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/phase3/C01_CS149_GUIDED/04_S01_FULL_LESSON.md) | L1–79 | S01 入门教案和教师纠错路由；不要求当前重做 | 读取并对照 |
| S06 | [05_LEARNER_NOTES.md](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/phase3/C01_CS149_GUIDED/05_LEARNER_NOTES.md) | L1–61 | 唯一有详细当场学习困难的 S08；只记录整理后的历史课堂反馈 | 读取并对照 |
| S07 | [TASK.md](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase3/C01/TASK.md) | L1–38 | 章节目标/最小 GPU 实证/正式退出要求；非已完成报告 | 读取并对照 |
| S08 | [CURRENT_STATE.md](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/CURRENT_STATE.md) | L1–152 | 动态唯一真源：S01–S07 已涉及、S08 当场讨论完、S09+GPU Gate 待完成 | 读取并对照 |

另按启动规则阅读 `AGENTS.md` 与 `COACHING_PROTOCOL.md`：它们是工作权限和资料分层的规范，不作为“学习某单元已经完成”的证据。

## 证据层级（必须严格分开）

1. **计划中**：课程索引、S01–S09 讲义、问题库、S01 教案说明“应该学什么”，即使写得完整也不能证明学生已经回答、理解或独立实现。
2. **历史状态报告**：`CURRENT_STATE.md` 说 S01–S07 *已涉及*，S08 *当场讨论完成*，下一步 S09 与 GPU 观察；它没有列出 S01–S07 各节所有独立作答。
3. **学习过程摘要**：`05_LEARNER_NOTES.md` 对 S08 有明确的“误解→纠正”记录，是本次唯一细到个人困难/代码锚点的单元级原档。但仍是当时网页端讨论的**整理笔记**，不是逐条原始消息。
4. **独立回答/设备实测**：S08 讲义和问题库的例题、时间参数都不能算硬件实测。当前这八份资料没有呈现 S09 的真实回答、连续/跨步 GPU 访存实验、C01 Gate 已通过的证据；跨周无提示提取同样未记录。

## 需要保留的两种不对称

- **教学覆盖 ≠ 学习证据**：S01–S09 均有完整授课内容；正式当前进度只确认 S01–S07 曾讨论、S08 有较完整复盘、S09 未完成。这不是“九节都毕业”。
- **S08 机制理解 ≠ kernel 已独立写出**：当时讨论已处理 Warp/Block 的结果归属、barrier、Hillis–Steele/Blelloch 和教学时间模型；原笔记仍明确把独立开发 Scan、GPU 性能及长期保持留给后续。

## 已处理但不是本包独立访问的材料

- 课程引用 [Stanford CS149 官方讲次](https://gfxcourses.stanford.edu/cs149/fall25/lecture/)；本包只按冻结课程材料整理其“课程归属”，**没有重新校核 18 讲的官方幻灯片**。
- S08 当时的完整网页对话，以及本地 Codex/GPU 实验记录未进入本次阅读范围，等待 W08/W09 在其独立目录处理；W07 只记录缺口，不创建 Codex 工作任务。
- 未来 C02 Triton/IR/Kernel 内容、P4 runtime、P5 推理不属于此处“已学知识”，即使讲义预告也不纳入完成统计。

**覆盖结论**：规定的八份仓库文档均已完整读取；对原始消息、真实 GPU 执行与长期保持的覆盖仍为 `PARTIAL`。详见 [覆盖矩阵](COVERAGE_MATRIX.md)。
