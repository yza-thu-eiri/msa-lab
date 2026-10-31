# W06 · SOURCES：C07 / Gate 来源与历史版本边界

> 只审 **P2-C07 双层执行与 Gate P2**，不重复 C06 Router token/fitting 的专属结论。历史基准：`learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282`；派工基线：`f533c6411a0b5c4b16f5eac7087618a733769321`。本轮属于**整理稿与原文一致性核查**，不是重新运行 GPU。

## 本轮已实际阅读的 GitHub 固定版本

| 来源 | 已阅读范围 | 在 W06 的用途 |
|---|---|---|
| `docs/course_context/courses/phase2/C07/findings.md` | L1–402 全文 | learner 对四模式、T2C、offline oracle 的修正；迁移、单 probe、初期 queue、最终 population 的阶段差异 |
| `docs/course_context/courses/phase2/C07/progress.md` | L1–275 全文 | 过程证据与状态顺序：23/25/38/40 tests，stage100、tail、SIGILL、28/28 最终成功 |
| `docs/course_context/courses/phase2/C07/task_plan.md` | L1–130 全文 | 最终冻结任务合同、最小路径/退出范围、未触发的深层研究 |
| `docs/course_context/courses/phase2/GATE_P2/HANDOFF.md` | L1–92 全文 | Gate PASS 层级、P3 消费者、显式未证内容及 hash/归档边界 |
| `docs/course_context/courses/phase2/GATE_P2/findings.md` | L1–81 全文 | Capability matrix 与 scope classification |
| `docs/course_context/courses/phase2/GATE_P2/progress.md` | L1–68 全文 | 测试记录、闭合时点、当时 Git 状态与风险 |
| `docs/learning/P2_C07_TWO_LAYER_INTERACTION_TASK.md` | L1–122 全文 | 原先定义的 question、四状态、四路径、owner 和不同成本口径 |
| `docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md` | L945–1062（主案 VII） | 已有的完整 Router 调查查账版；避免为 C07 再造竞争的长文 |
| `docs/learning/MSA_ROUTER_REVIEW_GUIDE.md` | 参照主入口及 C07 主题，仅导航用途 | 成熟的四问阅读版已有双层结论，不应该复制第二篇 |

来源永久定位：仓库 `be0f2c8df17592b4a000fc71f8e7c85b79a5c282`；文件及行号详见 [CLAIMS.md](CLAIMS.md) 中的 pinned GitHub URL。来源报告的数据分级为 `document-reported`。

## 已补查的项目对话与本地课程归档

1. 项目历史对话线索可定位 **2026-08-30** 的早期计划：旧 P2-C07 是 Gate 后 optional Dense→MSA continued pretraining，并非最终的两层传播章节；**2026-10-09** 主线重构提过合并 C06/C07 研究；**2026-10-23** 现存 Findings/Progress 中有 learner 对四状态、T2C、oracle/hindsight 的明示纠正；**2026-10-29** 可恢复的 GPT 复盘描述 C07 已闭合与 Gate PASS。
2. 上传的 `02_PHASE_PACKETS_P2.zip/P2/08_P2-C07_OPTIONAL_CPT.md` 和 `06_FULL_COURSE_ARCHIVE_LOCAL_ONLY.zip` 内 v1.5 skeleton 提供**早期课程版本**（CPT optional）；它们不包含 2026-10-23 后新 C07 的 full run 或原始 GPT/Codex 会话，且归档明确 `LOCAL_ONLY`，**未上传 GitHub**。
3. 私人对话检索没有恢复 10-23 当天关于四状态/稳定阈值/切换成本的逐条消息正文或精确 message ID，只有项目笔记内的明确 learner correction 及少量历史摘要。这允许写“章节档案记录过 learner 决策”，**不允许冒充今天无提示掌握**。
4. 历史设计演进不是同一版文件相互矛盾：v1.5 optional CPT、2026-10 初的重构提案、2026-10-23 启动的新两层 C07、2026-10-29 完结和 Gate，是不同时间/版本的决策；不可静默将早期 optional CPT 当作最终 C07 未完成。

## 实际未取得的本地 Codex 工件

- `runs/c07_prepared/checkpoint_step_20000_dual_ff.pt`、所有 FF/SF/FS/SS 训练 paths/checkpoints、`stage100_summary.json`、`schedule_analysis.json`、`sequential_continuation_manifest.json`、`sequential_queue_status.json`、`postanalysis_queue_status.json`；
- `runs/c07_prepared/population_interaction_summary.json` 与 7×4 个 batch 详情；C07 的 zero-update replay、三次 endpoint eval 及 matched FP32/BF16 评估数据；
- 历史 Git `2371cda` closure 的本机位置与 PDF 版本、未追踪 `runs/` 的备份/哈希状态。本轮固定 Git Tree 中 `runs/` tracked 个数为 **0**，只证明远端未追踪，不证明本地缺失。
- 由于未访问原始 CSV/JSON/checkpoint，本轮不能独立重算 schedule、support、interaction 的任何数值。相关静态源文件和 11 个 C07 分析/队列脚本在 Git Tree 中存在，但其存在并不证明旧 run 已被重新复现。

**Codex 只读补提方案**见本目录 [LOCAL_CODEX_FOLLOWUP.md](LOCAL_CODEX_FOLLOWUP.md)；对话全文进一步补查归 W08，不伪造缺失记录。既有 Gate handoff 关于 `2371cda`“尚未 push”的表述只表示**该文档当时**的状态，不应在整理稿中当成当下同步事实。

## 资料覆盖结论

`repository_document_coverage=COMPLETE_FOR_W06_CORE`；`historical_conversation_coverage=PARTIAL`；`raw_experiment_artifacts=UNVERIFIED_LOCAL`；`long_term_learner_retention=UNKNOWN`。材料整合可独立验收，但不能宣称所有历史素材已齐。
