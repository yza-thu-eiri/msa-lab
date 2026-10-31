# Local Codex 证据全面提取｜从这里开始

**工作分支**：`knowledge/local-codex-extraction`  
**仓库**：`yza-thu-eiri/msa-lab`  

> **当前任务：Stage G — 向私人 GitHub 分支提交可复查的 MSA 原始技术证据。** Stage 0–F 已完成，无须重跑。请直接执行 [REVIEW_HANDOFF_TASK.md](docs/knowledge/local_extraction/REVIEW_HANDOFF_TASK.md)；这里原先的 Stage 0/A 启动词是历史初始化说明，不再用于当前执行。用户已授权必要的项目原会话和日志不脱敏提交，但必须排除密钥、凭据与无关项目材料。

**入口**：[任务导航](docs/knowledge/local_extraction/README.md)  
**执行顺序**：[分阶段 Runbook](docs/knowledge/local_extraction/STAGES.md)  
**完整要求**：[MASTER_TASK.md](docs/knowledge/local_extraction/MASTER_TASK.md)  
**进度真源**：[PROGRESS.md](docs/knowledge/local_extraction/PROGRESS.md)

## 给本地 Codex 的直接启动词

> 本次只执行 `knowledge/local-codex-extraction` 分支内的本地历史证据提取任务。先读取仓库根目录 `AGENTS.md`、`docs/course_context/CURRENT_STATE.md` 与 `docs/knowledge/local_extraction/{README,STAGES,MASTER_TASK,PROGRESS,PUBLICATION_RULES}.md`。确认所在分支、工作树、允许扫描的 MSA 项目目录及仓库外的私有输出目录。**先完成 Stage 0 和 Stage A（W09 一次性 Inventory），每完成一个 stage 更新非敏感进度并报告结果，不直接越过验收门。** 任何现有源码、测试、实验目录、私有日志只读，不重跑 GPU/pytest，不写入其他 WID 分支。找不到的证据报告不可用，不编造。不得将原始 sessions、完整 ChatGPT 导出、checkpoint、私有日志、全量 token CSV 提交 GitHub。

## 工作树建议

如果原本工作目录有未提交修改，**不得在原目录切换分支或清理**。可由用户或获授权 Codex 建立独立 worktree：

```bash
git fetch origin knowledge/local-codex-extraction
git worktree add -b knowledge/local-codex-extraction ../msa-local-codex-extraction origin/knowledge/local-codex-extraction
```

若该本地分支/工作树已经存在，复用它而不是覆盖；若无法安全建立，报告阻塞。新工作树只用于任务管理与经过审阅的非敏感文档；`runs/` 与 Codex 原会话证据仍从获授权的**原本地路径只读**访问，不假设它们在新 worktree 中存在。

**特别说明**：本分支只承接本地提取任务，不代表 W01–W09 已验收或 W90 已开始。