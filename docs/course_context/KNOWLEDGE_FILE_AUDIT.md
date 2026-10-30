# MSA 双端知识整理：T1 文件归属审计

> 2026-10-30 / 整理分支 `chore/gpt-codex-knowledge-rebuild` / 依据 `learn/phase3` 起点 `be0f2c8df17592b4a000fc71f8e7c85b79a5c282`。此表是一次性整改审计，不成为新课程状态源。

## 权威归属矩阵

| 信息/材料 | 主权威位置 | 读取范围 | 整改判定 |
|---|---|---|---|
| 当前 Phase、Chapter、Study Unit、下一个任务 | `docs/course_context/CURRENT_STATE.md` | 双端启动必读 | **保留唯一权威**；其他文件不复制当前值 |
| 课程路线、章节知识目标 | `docs/learning/AI_INFRA_CURRICULUM.md` / Chapter 学习索引 | 设计课程时读 | 保持稳定，不按单次问答改 |
| 具体 Chapter 的学习/代码/Gate 合同 | `docs/course_context/courses/phase3/C01/TASK.md` 或历史 task card | 当前章节启动读 | 稳定合同；不写对话流水 |
| 教学动作、阶段收口、提取式复习 | `docs/learning/COACHING_PROTOCOL.md` | 两端教学操作读 | 已有制度；保留并按需纠错 |
| Codex 权限、分支、源码保护 | 根目录 `AGENTS.md` | Codex 必读 | 保留硬权限，不用本审计覆盖 |
| P1 学员理解及难点 | `PHASE1_LEARNING_RETROSPECTIVE.md` | 冷档 / 复习时读 | 质量较高；不改写历史判断 |
| P1 技术总结和可再用合同 | `PHASE1_SUMMARY.md` | 跨章迁移时读 | 保留，链接引用 |
| P2 API / Tensor 困难 | `PYTORCH_PHASE2_NOTES.md` | 按需 | 包含 C01-C03 实际知识；不等于 P2 全部 |
| P2-C03 系统集成复盘 | `P2_C03_CLOSURE_AND_C04_BRIDGE.md` | 冷档 | 很适合做章节 closure 的结构参考 |
| P2-C04–C07 设计与证据 | `courses/phase2/{C04..C07}/findings.md` / `progress.md`、Router Playbook | 冷档 / 实验研究 | **长文保留**，不做破坏性压缩 |
| P2 成果/Gate | `courses/phase2/GATE_P2/HANDOFF.md` | Phase 交接 | 技术结果已收口；缺独立的个人学习复盘 |
| P3-C01 实际学习难点 | `phase3/C01_CS149_GUIDED/05_LEARNER_NOTES.md` | Study Unit 复习 | S08 已有；S01-S07 须来源核查后补，S09 未学不能预写 |
| 重要机制后续迁移 | `KNOWLEDGE_RETENTION_MATRIX.md` | 复习/迁移时 | 只收长期高价值知识，不保存当天进度 |
| 课堂完整原始推导 | GPT 对话 / Codex 会话、必要时 findings/notes | 仅有权限且可读取时 | 对话不自动等于 GitHub 留档；原始不可查时不可编造 |
| 图/日志/checkpoint | `runs/`、trace、实验报告及来源 SHA | 按需 | 不因 GitHub 文档有路径就宣称远程存在 |

## 当前实证观察

1. P2 有实际学习笔记，但 `PYTORCH_PHASE2_NOTES.md` 条目集中 C01–C03；C04–C07 的知识更散落在 findings 和专题实验笔记里。这是**精炼复习入口不连续**，不是学习没有发生。
2. P2 Gate Handoff 证明的是技术合同和 tiny-model 实验范围，不是学员跨周记忆水平。P2 能力复盘应另行标注证据种类。
3. P3-C01 当前只确认 S08 的实际 learner-notes 文件，S01–S07 有课程讲义，讲义并不能证明学员逐节独立掌握。应结合真实对话或实验行为补述。
4. 曾有过 control-plane 文档膨胀问题；此前 `DOCUMENTATION_CONSOLIDATION_PLAN.md` 的“热路径短、历史文件冷存”原则仍然适用。**不要再建另一套 CURRENT_STATE 或逐轮 TASK 日志。**

## 风险 / 边界

- **并发编辑**：GPT 云端提交的 head 与 Codex 本地工作树可能不同；只有远端 commit 可作为共同事实，不能假设未 push 的实验文件已交接。
- **个人证据**：区分“用户提出疑问”“AI 给过解释”“用户当场确认理解”“用户无提示再现”“真实编程和测量”。不据课表升级熟练度。
- **历史归档**：只把旧资料从默认热路径移走或增加链接，不删除独特错误尝试、旧参数和证据。
- **公共推送**：不要把未审核的会话原文、隐私、机密训练数据和外部工作材料复制到公开 GitHub。
- **课程边界**：S08/09 对 Scan 性能讨论仍属于课堂假设；P3-C01 GPU 实测和 Gate 未通过。

## T1 验收

- [x] 核心文件职责分类完成。
- [x] 单一状态权威确认。
- [x] 已列明主要缺口及不能倒填的证据。
- [ ] 脚本化全仓相对路径与 Markdown 断链检查：留到 T7 在具有本地克隆的环境执行；当前仅逐项核对主要链接。
