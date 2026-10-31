# W03 · 本地 Codex 补充提取任务（只读、限定来源、可失败退出）

> 后续由用户交给**能访问本地 msa-lab / Codex 会话文件的代理**执行。本次 ChatGPT 已检查 GitHub 冻结来源和可检索的项目对话摘要；**不要让 Codex 重做已完成的 GitHub 内容整理，也不能假设 Codex 有 ChatGPT 历史对话访问权**。

## 目标

补充 W03 在 C04/C05 训练/实现过程中，现有远端 Git 和项目对话摘要无法确认的**本地证据**；只找证据，不重跑 GPU、不下载数据、不批量导出原始会话。

优先级依次：

1. **本地 Codex 工作记录中的 learner 自己写过什么、哪里被纠正/补丁成功**。目标时间窗口：2026-09-13 至 2026-09-20，关键词 `P2-C04`、`routing_kl_gqa`、`teacher detach`、`x_attn.detach`、`P2-C05`、`warmup_steps`、`full/sparse`、`exact resume`。仅在用户授权的项目 Codex session/worktree/日志目录搜索。先列候选文件/日期/大小/是否可访问，再逐项取最小片段；不得扫描其它应用或隐私资料。
2. **C04/C05 真实实现历史**：如本地 git 有可追溯提交/工作树记录，标记实际 SHA、branch、对应文件、已执行测试及关键 learner patch；不要将 GitHub 现有最终代码假设为每个历史 step 的精确版本，不得凭 git reflog 猜出已丢失的 dirty patch。
3. **测试与 checkpoint 原始记录（仅若存在）**：匹配 C04 的 `tests/test_routing_kl.py`、`tests/test_msa_routing_integration.py`，C05 的 `tests/test_warmup_mode.py`、`tests/test_msa_warmup_integration.py`、`tests/test_msa_exact_resume.py`。GitHub **已跟踪这些测试文件**，不要当作本地缺失；只查找当时 stdout / logs / run-manifest / reproducibility gaps。如果没有独立 raw 输出，直接标 `NOT_FOUND`。
4. **W03 历史版本冲突的来源辨别**：检查是否有本地旧课包或对话说明，为什么早期 `P2/06_P2-C05_WARMUP_AND_SWITCH.md`（v1.5）曾写“checkpoint 保存 mode”，但 9 月冻结 C05 Task/Findings 改为从 global_step + warmup_steps 派生、不另存 mode。只提客观存在的决策证据，不推测动机。

## 已知可从 GitHub 获得、无需重新提取的证据

固定原始代码：`learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282`，包括：

- `docs/course_context/courses/phase2/C04/{findings,progress,task_plan}.md`
- `docs/course_context/courses/phase2/C05/{findings,progress,task_plan}.md`
- `docs/learning/P2_C04_ROUTING_KL_DESIGN_TASK.md`
- `docs/learning/P2_C05_WARMUP_SWITCH_RESUME_TASK.md`
- 上述五份 `tests/` 文件、`src/msa_lab/reference/routing_kl.py`、`src/msa_lab/training/{mode,checkpoint}.py`

**重点不是重述这些文件，而是补充只有本地才可核验的 Codex patch / 纠错对话 / 原始运行证据。**

## 安全执行流程（只读）

1. 用 `pwd`、`git status --short`、`git branch --show-current`、`git rev-parse HEAD` 记录当前目录和版本。若工作区脏，**仍只读**，不要 reset、checkout、clean、stash、rebase，也不要 `git gc`。
2. 在项目目录先用 `find` / `rg --files`（限定目标目录）列出 `C04/C05` 日期的候选日志文件，过滤 `*.jsonl`、`*.log`、`*.md`、`*.txt`、已有 git history。若 Codex 原始 session logs 在其它用户私有位置，需确认已被用户明确授予访问范围；不要遍历整个 home 目录或私密 Apps 数据。
3. 用只读 `git log --all --oneline --decorate --since=2026-09-12 --until=2026-09-21`、`git show --stat <sha>` 对照 C04/C05 冻结与 patch 边界。没有历史 patch 时标 `UNKNOWN`。
4. 仅当存在**文件级引用与可解释的测试背景**时抽取：学习者提问/修正、实际 patch 责任、失败症状、最终决策和精确证据边界。不得导出密码、token、邮箱、私密聊天原文、巨量 stdout 或完整 checkpoint。
5. 若需要再次运行 PyTest/GPU，**本任务不授权**；单独提出待确认请求，不把“测试源代码能读”写成“这次测试运行通过”。

## 交付格式（仅给用户本地，不自动推送）

放在本地项目范围外的安全输出目录或用户指定路径，例如 `./local_export/W03_C04_C05/`（如果仓库会自动同步，请换为仓库外目录）。交付：

- `W03_LOCAL_SOURCE_INVENTORY.md`：候选来源、可访问性、SHA/mtime/页行或消息片段定位、局部结论；
- `W03_LOCAL_LEARNER_PATCH_AUDIT.md`：真实 learner 操作/提问/困难→Codex 反馈→有无补丁/后续成功的证据，区分用户本人和助手行为；
- `W03_LOCAL_EVIDENCE_GAPS.md`：`FOUND / PARTIAL / NOT_FOUND / NO_PERMISSION / NOT_CHECKED`，包括旧 v1.5 mode 保存设计与最终 derived-mode 决策是否有原对话；
- `W03_LOCAL_EXTRACTION_QA.md`：抽查至少 6 项客观主张与原始载体一致，说明遗漏/敏感信息过滤。

**不得**在未经用户逐项审阅前自动把上述资料 push 到公开 GitHub；对外可共享版本仅包含脱敏后的技术主张与路径/Hash，且必须先经过 W03 文档来源一致性验收。

## 停机与回传

输出 4 个 Markdown + 一份简短统计，报告：

```text
W03 Codex local supplement
scope: 2026-09-13..2026-09-20
local sources found / read / unavailable:
learner-specific moments verified:
historical run stdout found:
historical patch provenance found:
v1.5 mode decision evidence found:
unresolved:
output paths:
STOP (no code writes, no tests, no Git push)
```

即便全部 `NOT_FOUND` 也可以完成**本地可访问性检查**闭环；这不等于 W03 历史来源覆盖完整。没有原始证据的学习效果与设计动机始终保持未知。
