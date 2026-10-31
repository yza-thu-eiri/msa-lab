# MSA 本地历史证据提取｜分阶段任务导航

本分支负责让本地 Codex 从被用户授权的 MSA 工程、原始运行工件与 Codex 项目会话中，逐步找回 GitHub 没有保存的证据，供 W01–W09 后续独立验收。**分支创建和任务书上传，不代表本地盘点已执行。**

## 先读哪些文件

1. [STAGES.md](STAGES.md)：按阶段推进、前置依赖、每阶段停止与验收条件。
2. [MASTER_TASK.md](MASTER_TASK.md)：**技术取证范围和逐项检查的权威任务书**，涵盖 W01/W03/W04/W05/W06/W08/W09。
3. [LOCAL_TASK_MATRIX.csv](LOCAL_TASK_MATRIX.csv)：按 workstream 的机器可读任务总览。
4. [PROGRESS.md](PROGRESS.md)：**进度真源**；只记可公开的状态、覆盖范围和文件别名，不贴私有原始材料。
5. [PUBLICATION_RULES.md](PUBLICATION_RULES.md)：哪些材料必须仅留本机、哪些可以在本分支更新，以及脱敏验收规则。

## 权责划分

- **W09 是唯一目录盘点与工程证据索引 owner**。W04（R0–R8）、W05（C06-C/D）、W06（C07/Gate）在同一 inventory 上做专题核对，不重复扫描整个 `runs/`。
- **W08 是本地 Codex 技术会话索引 owner**。W01（P1）/W03（P2 C04/C05）消费对应学习事件；W02/W07 的学习行为缺口由 W08 顺带覆盖，不独立遍历会话目录。
- **ChatGPT 网页/归档原始对话是另一种来源**：仅在用户主动提供相关导出并授权时处理；否则 `BLOCKED_INPUT_NOT_PROVIDED`，不得把 Codex session 伪装为 ChatGPT transcript。
- 原任务来源见 [MASTER_TASK 第 8 节](MASTER_TASK.md)，链接到 W01、W03、W04、W05、W06、W08、W09 各自文档。

## 分支与数据分离

本分支从 `knowledge/dispatch-base` 派生，保留原学习源码与派工框架，**不修改** `src/`、`tests/`、`CURRENT_STATE.md`、原 Findings/Progress、其他 worker 的材料。根目录 `AGENTS.md` 已为此分支设置仅限本目录和根入口文件的特例。

- **私有证据输出**：用户允许的仓库外目录 `<PRIVATE_OUTPUT_ROOT>/`；原始日志、checkpoint、会话、ChatGPT 导出只在原授权存储读取，绝不自动发布。
- **GitHub 文档输出**：`PROGRESS.md` 中的阶段状态、最小非敏感索引、来源冲突摘要（不含原文或敏感路径）；可在对应阶段提交此目录中的脱敏进度。
- **本次不做**：重训、测试/GPU 重跑、推断学员长期记忆、合并任一 WID 或修改正式课程结论。

## 如何推进一次 Codex 会话

读取 `PROGRESS.md`，选择**第一个满足依赖的未完成阶段**；检查被授权的扫描 roots 与私有输出路径；执行该阶段的任务与来源 QA；只更新脱敏状态；汇报实际读到/没读到什么和下一阶段的前置条件；**然后停止**。下一次会话再继续。

总验收是来源可查、数值有口径、失败有边界、同一资产不被重复计算。找不到文件也可完成盘点，但需明确 `DONE_WITH_GAPS`，不能虚构成功。