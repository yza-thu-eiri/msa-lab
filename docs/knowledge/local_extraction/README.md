# MSA 本地历史证据提取｜分阶段任务导航

> **当前最高优先级：Stage G，完整原文交接。** Stage 0–F 已由本地 Codex 记录完成；用户已授权审查所需的 MSA 技术原始会话与实验日志上传至确认 PRIVATE 的 GitHub 分支，不再强制脱敏。**Codex 请先执行 [REVIEW_HANDOFF_TASK.md](REVIEW_HANDOFF_TASK.md)，其交接与权限规则优先于下面的旧阶段性说明。**

本分支负责让本地 Codex 从被用户授权的 MSA 工程、原始运行工件与 Codex 项目会话中，逐步找回 GitHub 没有保存的证据，供 W01–W09 后续独立验收。**分支创建和任务书上传，不代表本地盘点已执行。**

## 先读哪些文件

1. [STAGES.md](STAGES.md)：按阶段推进、前置依赖、每阶段停止与验收条件。
2. [MASTER_TASK.md](MASTER_TASK.md)：**技术取证范围和逐项检查的权威任务书**，涵盖 W01/W03/W04/W05/W06/W08/W09。
3. [LOCAL_TASK_MATRIX.csv](LOCAL_TASK_MATRIX.csv)：按 workstream 的机器可读任务总览。
4. [PROGRESS.md](PROGRESS.md)：**进度真源**；只记可公开的状态、覆盖范围和文件别名，不贴私有原始材料。
5. [PUBLICATION_RULES.md](PUBLICATION_RULES.md)：Stage G 对 MSA 原始技术证据的私人仓库交接授权与凭据边界。
6. [REVIEW_HANDOFF_TASK.md](REVIEW_HANDOFF_TASK.md)：**当前执行任务**——从已有的 Stage F 私有产物生成 GitHub 可直接审查的原文与核算资料。

## 权责划分

- **W09 是唯一目录盘点与工程证据索引 owner**。W04（R0–R8）、W05（C06-C/D）、W06（C07/Gate）在同一 inventory 上做专题核对，不重复扫描整个 `runs/`。
- **W08 是本地 Codex 技术会话索引 owner**。W01（P1）/W03（P2 C04/C05）消费对应学习事件；W02/W07 的学习行为缺口由 W08 顺带覆盖，不独立遍历会话目录。
- **ChatGPT 网页/归档原始对话是另一种来源**：仅在用户主动提供相关导出并授权时处理；否则 `BLOCKED_INPUT_NOT_PROVIDED`，不得把 Codex session 伪装为 ChatGPT transcript。
- 原任务来源见 [MASTER_TASK 第 8 节](MASTER_TASK.md)，链接到 W01、W03、W04、W05、W06、W08、W09 各自文档。

## 分支与数据分离

本分支从 `knowledge/dispatch-base` 派生，保留原学习源码与派工框架，**不修改** `src/`、`tests/`、`CURRENT_STATE.md`、原 Findings/Progress、其他 worker 的材料。根目录 `AGENTS.md` 已为此分支设置仅限本目录和根入口文件的特例。

- **私有证据源**：用户允许的仓库外目录 `<PRIVATE_OUTPUT_ROOT>/`。Stage G 可复制与 MSA 审查相关的原始技术会话/配置/日志到本分支 `review_handoff/`；checkpoint 权重和无关私人会话仍留本机。
- **GitHub 审查输出**：`review_handoff/` 的真实技术原文、可复查数据/索引和 QA，以及 `PROGRESS.md` 的交接状态；不要求机械脱敏，但严禁上传密钥/凭据。
- **本次不做**：重训、测试/GPU 重跑、推断学员长期记忆、合并任一 WID 或修改正式课程结论。

## 如何推进一次 Codex 会话

**当前请执行 Stage G**：直接读取 `REVIEW_HANDOFF_TASK.md`；基于已取得的 Stage 0–F 私有产物生成可从 GitHub 访问的原文证据，提交并 push 后停止等待 ChatGPT 审查。原先逐阶段启动流程仅用于回溯 0–F，不应再次扫描。

总验收是来源可查、数值有口径、失败有边界、同一资产不被重复计算。找不到文件也可完成盘点，但需明确 `DONE_WITH_GAPS`，不能虚构成功。