# MSA 知识整理：并行派工基线 v2

本分支只用于文档整理派工，不改变课程进度。冻结来源：learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282。旧 chore/gpt-codex-knowledge-rebuild 只读参考，不能当源事实或并行祖先。

## 十个独立任务

| ID | 分支 | 主题 | 唯一写入 |
|---|---|---|---|
| [W01](tasks/W01_phase1.md) | knowledge/w01-phase1 | P1 Attention/GQA/数值 | docs/knowledge/workstreams/W01/ |
| [W02](tasks/W02_p2-index.md) | knowledge/w02-p2-index | P2 C01–03 Index/Selection | docs/knowledge/workstreams/W02/ |
| [W03](tasks/W03_p2-training.md) | knowledge/w03-p2-training | P2 C04–05 KL/Resume | docs/knowledge/workstreams/W03/ |
| [W04](tasks/W04_p2-c06-fitting.md) | knowledge/w04-p2-c06-fitting | C06 A/B/B2.5 KL 平台 | docs/knowledge/workstreams/W04/ |
| [W05](tasks/W05_p2-c06-function.md) | knowledge/w05-p2-c06-function | C06 C/D 功能与切换 | docs/knowledge/workstreams/W05/ |
| [W06](tasks/W06_p2-c07-gate.md) | knowledge/w06-p2-c07-gate | C07 两层与 Gate | docs/knowledge/workstreams/W06/ |
| [W07](tasks/W07_phase3.md) | knowledge/w07-phase3 | P3-C01 GPU 学习 | docs/knowledge/workstreams/W07/ |
| [W08](tasks/W08_gpt-dialogs.md) | knowledge/w08-gpt-dialogs | GPT 学习对话证据 | docs/knowledge/workstreams/W08/ |
| [W09](tasks/W09_engineering-evidence.md) | knowledge/w09-engineering-evidence | Codex/运行产物溯源 | docs/knowledge/workstreams/W09/ |
| [W10](tasks/W10_wiki-platform.md) | knowledge/w10-wiki-platform | Wiki Schema/Ingest/Lint | docs/knowledge/workstreams/W10/ |

所有 worker 必须从 W00 最终提交 SHA 分支，而不是从其它 worker 或旧试点创建。十个任务**共享只读来源，但绝不共享写入路径**。W90 负责在用户逐支验收后串行整合，最后再决定是否向 learn/phase3 提 PR。

## 交付规则

W01–W09：在自己目录提交 SOURCES.md（实际读过哪些段落）、CLAIMS.md（原文→提炼→前提与否定）、REVIEW_CANDIDATES.md（小而可复习，已有成熟文档只链接）、QA.md（至少8条高价值主张或不足全查，与原文逐条一致性对照）。W08 还交 CONVERSATION_EVIDENCE.md，W09 还交 ARTIFACT_INVENTORY.md。W10 按独立卡交 SCHEMA.md、lint.py、fixtures、EVALUATION.md、SOURCES.md、QA.md（实际运行结果）。

**验收的是知识整理忠实性**，不是重跑技术实验。QA 要检查数字/单位、否定、结论强度、适用范围、用户真实作答、去重及链接。材料质量与来源覆盖单独记录：material_quality = PASS/REVISE/INCOMPLETE；source_coverage = COMPLETE/PARTIAL。W08/W09 由于对话或本地 runs 权限可能受限，允许高质量的范围内交付，但必须显式 PARTIAL，不可声称全面完成。

## 入口

- W00_BASELINE_BOOTSTRAP.md：固定基线与分支例外。
- REVIEWER_CHECKLIST.md：逐支原文一致性检查。
- STARTUP_COMMANDS.md：启动工作树、提交与停止规则。
- W90_INTEGRATION.md：串行接受与合并。
- DESIGN_REVIEW.md：v1 设计问题与修复。
- tasks/W01_phase1.md 至 tasks/W10_wiki-platform.md：十张可直接交给 agent 的任务卡。

用户验收之前，任何 worker 不得修改 CURRENT_STATE、源码/测试、既有 Learner Notes、原始 Findings/Progress、正式 Wiki 或其它 worker 的输出。
