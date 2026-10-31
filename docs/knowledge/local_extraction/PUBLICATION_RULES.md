# 原始数据、私有报告与 GitHub 进度的隔离规则

本分支面向 GitHub 可见性**保守处理**：即使某个 GitHub 仓库当前为 private，也不将原始用户私密会话或海量实验工件当作可公开内容。用户可逐项选择是否发布摘要。

## 三类数据

| 数据类别 | 例子 | 默认位置 | 是否可直接提交此分支 |
|---|---|---|---|
| S0：现有技术来源 | 已跟踪的任务文档、Git commit ID、既有公开 GitHub 引用 | 现有仓库 | 可以**链接**，一般不复制 |
| S1：非敏感取证进度 | 已检查 root 的抽象别名、文件数量、`OBSERVED_LOCAL`/缺失等级、聚合后 QA 结果 | `docs/knowledge/local_extraction/` | 仅在清除敏感信息后允许 |
| S2：原始/可能敏感材料 | 绝对本机路径、完整 session、网页聊天导出、账号与 token、原始大日志、token-level CSV、私有数据集、checkpoint、trace 原文件 | 用户授权的仓库外私有目录 | **禁止自动提交或上传** |

即使 S1 文件名包含 "public safe"，也只能作为**候选摘要**；Codex 不得自行把其内容并入 W01–W09 主学习总结。

## Codex 的精确写权限

本分支上的以下改动允许：

- `docs/knowledge/local_extraction/PROGRESS.md`：在每阶段输出私有文件后，填入非敏感状态与概要。
- `docs/knowledge/local_extraction/` 内的非敏感交接索引/QA 补充：仅包含抽象化来源标识、数量、状态、无敏感内容的技术性冲突摘要。
- 如任务要求修正派工协议，先记录为何需要调整，不得静默降低只读、安全与证据等级标准。

默认**禁止**修改：`src/`、`tests/`、`CURRENT_STATE.md`、`docs/course_context/`、`docs/learning/`、`runs/`、`evidence/` 下的历史材料及 `docs/knowledge/workstreams/WXX/`。

`MASTER_TASK.md` 中的“不得 checkout/commit/push/修改”属于**原始训练仓库、实验工件和私有取证阶段的保守规则**；为便于逐步交接，用户在这条新分支上**仅授权以上任务文件与脱敏进度**的单独文档提交。对原训练 worktree 的读写禁令没有放宽，不得借此跨分支推送 WXX 或自动 W90 集成。

## 默认禁止的动作

- 不运行任何 GPU/训练/pytest，不修改历史实现后再称为原始结果。
- 不从未知来源加载 `.pt/.pth` 对象；可以仅计算文件大小/校验 hash。
- 不递归扫描整个 home/其他项目或私人 App 目录；Codex 会话目录须先获得明确授权和与 MSA 的项目关联。
- 不把历史 run manifest 里的 commit 当作完整 dirty patch，也不把 source-reported 数字写成 recomputed。
- 不复制任何未经用户允许的完整 ChatGPT 导出；没有真实导出就写 `BLOCKED_INPUT_NOT_PROVIDED`。
- 不使用 `git reset/clean/force push`，不合并学习/知识分支；已存在的 dirty state 原样保留。

## 提交前的最小安全自审

1. `git diff --name-only`：只有本目录内允许的文档（和经过明确授予的根入口任务文件）。
2. 人工/脚本审查新增内容：无 secrets、账号、私人绝对路径、整段用户私人会话、checkpoint/原始数据。
3. 所有具体数字标明 `DOCUMENT_REPORTED` / `OBSERVED_LOCAL` / `HASH_VERIFIED` / `RECOMPUTED_FROM_LOG`；不能含糊称“已复现”。
4. 更新 [PROGRESS.md](PROGRESS.md) 的 stage 状态，写清证据与实际限制。**私有原始报告仍只在本机。**
5. 再做一次 `git status --short`；确保不存在原课程文件或其他 work 的越界修改。满足条件才允许非敏感文档 commit/push；否则先停下报告。

## 消费与验收

W09 拥有跨包文件 inventory，W08 拥有本地会话事件事实；各 WXX 仅消费与自己研究任务相关的已脱敏信息。正式结论更新、Review 改稿、W90 合并均需要用户在后续明确批准。**本分支任务已完成 ≠ 新复习材料已验收。**