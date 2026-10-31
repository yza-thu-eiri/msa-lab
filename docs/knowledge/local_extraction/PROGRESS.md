# 本地证据提取：阶段进度真源

> 创建状态（2026-10-31）：**尚未在原机器运行 Codex 提取**；以下全为待办。填写只允许使用可公开的进度、来源别名与统计，不写私人绝对路径、raw 会话、checkpoint 内容或 token-level 数据。

## 当前执行指针

- 当前阶段：**Stage A**（W09 一次性 inventory 与 Codex session 最小索引）。
- 上一个完成阶段：**Stage 0 — DONE**（2026-10-31）。
- 下一前置门：Stage A 完成后停止回报；后续 B/C 阶段均复用 W09 catalog。
- ChatGPT 全量导出：**NOT_PROVIDED / CONDITIONAL**（无用户提供资料前不执行）。
- 工作分支：`knowledge/local-codex-extraction`，仅供本地取证任务与非敏感进度。

## 执行状态

| Stage | Work | 前置依赖 | 当前状态 | 本地私有报告（仅文件别名） | QA / 缺口 |
|---|---|---|---|---|---|
| 0 | 环境、授权、私有输出根 | 用户授权 | DONE | 00_MASTER_SCAN_MANIFEST.md | 未提供额外 runs 归档根；仅限已登记 MSA worktree 与项目关联 Codex sessions |
| A | W09 总盘点 + Codex session 最小索引 | 0 | IN_PROGRESS | W09/ | 只扫描白名单一次；不加载 checkpoint |
| B1 | W04 R0–R8 | A | NOT_STARTED | W04/ | — |
| B2 | W05 C06-C/D S1–S3 | A | NOT_STARTED | W05/ | — |
| B3 | W06 C07/Gate | A | NOT_STARTED | W06/ | — |
| C1 | W01 P1 学习/改动证据 | A | NOT_STARTED | W01/ | — |
| C2 | W03 C04/C05 学习/改动证据 | A | NOT_STARTED | W03/ | — |
| C3 | W08 本地 Codex 学习事件（含 W02/W07 补查） | A；可复用 C1/C2 | NOT_STARTED | W08/ | — |
| D | W08 ChatGPT 真实导出（可选） | 用户提供且授权 | BLOCKED_INPUT | W08/GPT_EXPORT_BLOCKER.md（尚未创建） | 等待输入 |
| E | 全局来源对照与 QA | A、已执行的 B/C/D | NOT_STARTED | 00_*/ | — |

`DONE_WITH_GAPS` 表示访问与报告工作完成但部分原始资料不存在/不可访问，**不是**“来源全部恢复”。Stage D 的阻塞不妨碍 E 对已取得的本地内容进行限定范围验收。

## 阶段更新模板（每完成一次填一条）

### [2026-10-31] Stage 0

- 本次使用的 MSA 原工程 root alias：`TASK_REPO`、`DETACHED_MSA_WORKTREE`；私有输出 root alias：`PRIVATE_EXPORT_20261031`。绝对路径未写入本文件。
- 授权 roots 数 / 实际已检查 roots 数：`6 / 6`（runs、evidence、Git、同项目 worktree、active sessions、archived sessions）。
- 可读取的真实来源数 / 不可读取数：`6 / 0`（Stage 0 只验证 root 可达性，不等于逐文件盘点）。
- 本轮数据处理方法：只读 `git status/branch/HEAD/worktree`、受限深度目录检查、输出目录写权限与模式检查。
- 已交付的本地私有文件**名**：`00_MASTER_SCAN_MANIFEST.md`。
- 发现的矛盾或未解限制：任务分支 HEAD 与冻结学习来源 SHA 不同，属预期的派工分支差异；未提供额外 runs 归档根；ChatGPT 导出未提供。
- QA 对照证据：任务工作树与同项目 detached worktree 均 clean；私有输出目录模式 `0700` 且可写；当前仓库可见 C06/C07 runs 与 profiler traces。
- 下一阶段与依赖：Stage A 已满足前置条件；必须复用单一 W09 catalog，后续不得重复全库扫描。
- 是否触及代码、GPU、测试、原始资料上传：`NO / NO / NO / NO`。
- Codex 状态：`READY_NEXT_STAGE`。

## 完成验收时应能回答

1. W09 catalog 是否来自真实本地读取，而不只是抄现有 Findings？
2. W04/W05/W06 的日志/指标重算是否与本来属于不同 run 的数据分开？
3. W01/W03/W08 的本地 learner 行为是否有可定位会话/补丁，分清 AI 与用户？
4. W08 GPT 原始导出是否真的存在，是否有明确授权与真实对话数？
5. 全部差异/缺口是否可追踪，不把“没扫到”误写成“永久丢失”？
6. 原源码、测试、课程状态、其他 worker 的工作树以及私有数据是否保持未改？

**此表未出现经本地 Codex 证实的 DONE 状态前，不得宣称任何本地取证工作完成。**
