# 本地 Codex 执行顺序与阶段验收

本文件提供**逐步执行顺序**；技术明细以 [MASTER_TASK.md](MASTER_TASK.md) 为准。Codex 每次默认只执行用户指定的阶段；没有额外指定时，从 [PROGRESS.md](PROGRESS.md) 最早未完成且依赖满足的阶段开始，完成后停下回报，禁止自动越过需要用户提供授权或数据的关口。

## Stage 0：本地环境、权限、输出根

输入：MSA 原 clone/相关 worktrees，用户明确授权的 runs 归档根、Codex 技术会话根，用户指定的仓库外私有输出根。

记录：原仓库 `pwd`、`git status --porcelain=v1`、branch、HEAD；允许扫描的路径白名单；可能不在白名单内的候选仅标 `UNAUTHORIZED`。新工作树用于查看本派工分支，不改变原训练工作区。

**完成门**：私有输出位置安全且可写；列出授权范围和首次访问结果。缺少必要路径/授权只写 `BLOCKED_INPUT`，不扩大到全盘扫描。

## Stage A：W09 一次性 Inventory（必须优先）

在已授权的本地目录找 `evidence/profiler_traces/`、`runs/c06_*/`、`runs/c07_*/` 与相关 run/config/log/checkpoint；建立真实 source→config→run→metric 链条；计算实际可读取文件 SHA256；区分历史报告 SHA 与本次实际 SHA。

**只扫描会话目录一次**：给本地 Codex technical sessions 建最小 manifest，后续 W01/W03/W08 按 locator 复用。

私有输出：MASTER_TASK §6 的总清单及 `W09/` 六份报告。其余阶段应从该 catalog 选源，不再重新全库扫描。

**完成门**：每个授权 root 都有 `checked / unreadable / not_found_in_scanned_roots` 等明确状态；raw run/会话文件没有进入 Git。

## Stage B1：W04｜C06 Router fitting

从 W09 catalog 定位 R0–R8、R4-pre、R5，校验运行 config/seed、32×128 fixed pool、LR 和评估口径；可使用 Python 标准库对**真实可见的原日志**重算，不运行训练。

**完成门**：四份 W04 私有交付；R3 seed 争议有“实物证据 / 无法证实”明确结论；无 raw 时不冒充重算。

## Stage B2：W05｜C06-C/D 功能结果

S1 token/cohorts/odd-flip，S2 Oracle/forced-local/support policy，S3 step20k 训练分叉与独立 trajectory5。复用 W09 源目录清单，禁止把不同 denominator、dtype、run 的数字混算。

**完成门**：`W05_LOCAL_SOURCE_AUDIT.md` 按 S1/S2/S3 覆盖，实际存在/缺失逐项落表；历史 dirty patch 不明就标未证。

## Stage B3：W06｜C07、双层切换与 Gate

核对 prepared dual-FF anchor、intervention、四态/四路径、schedule、7×4 population、FP32/BF16 评价差异、SIGILL 时间线、历史 77 tests 日志可用性。

**完成门**：四份 W06 私有交付；各指标保留 same-checkpoint/step/horizon/dtype/分母与来源层级，不将历史 `28/28` 当本轮 GPU 实测。

## Stage C1：W01｜P1 学习与代码归属

使用 W09/W08 的会话和 Git 索引，恢复 P1 backward、shape/axis、scatter-add、LSE 与 Profiler 的真实 learner/assistant/Codex 过程。不得由 Git commit 直接断言 learner 亲写。

**完成门**：五份 W01 私有文件，清楚标明“自发回答 / 提示后修正 / Codex 代写 / 来源未知”。

## Stage C2：W03｜P2 C04/C05 梯度与状态

提取两种 detach、KL reduction、FULL/SPARSE、global_step、exact resume 和 v1.5→最终设计的真实代码/会话证据。不得把旧课程方案误认为学习者原始对话。

**完成门**：四份 W03 私有文件，历史测试日志与测试源码存在明确区分。

## Stage C3：W08｜全阶段 Codex 学习事件

整合 P1/P2/P3 的用户指令、Codex 建议、补丁与调试事件；复用 session manifest，包含 W02/W07 的历史问题但不伪造 S09 Gate。

**完成门**：W08 本地学习事件和覆盖报告，标注真实 locator、证据等级及与 W01/W03 的去重关联。

## Stage D：条件性 GPT 原始对话

仅在用户**主动提供并明确授权** ChatGPT MSA 对话导出时执行。无输入时产出私有 `GPT_EXPORT_BLOCKER.md`，状态 `BLOCKED_INPUT_NOT_PROVIDED`；**它不阻碍其他阶段的完成**。

## Stage E：全局 QA 与交接

核对总目录、各 Work 输出、去重、至少每 Work 5 条（不足全查）及跨 run 10 条真实来源/数值/哈希；形成冲突台账与最终 `00_MASTER_SUMMARY.md`。没有 source 的数据保持空值。私有输出由用户收回后决定是否摘录进入各 WID。

**完成门**：提供完成/部分/阻塞状态、真实输出目录、未解来源冲突；标 `STOP`。不自动启动 W90、不合并工作分支。

## 阶段状态枚举

`NOT_STARTED` → `IN_PROGRESS` → `DONE` / `DONE_WITH_GAPS` / `BLOCKED_INPUT`。进度必须附上“实际执行了什么”的非敏感可查摘要；**有报告但未读取 raw，不应标 `HASH_VERIFIED` 或 `RECOMPUTED_FROM_LOG`**。
## Stage G（2026-10-31 用户追加授权）：向私有 GitHub 提交可审查原文

Stage 0–F 已记录完成。现在从它们的私有结果提取、复制必要的 **MSA 原始技术会话/相关 tool outputs/结构化实验原始日志** 到 `review_handoff/`，并提交完整来源索引、计算对照与结论审查表。**技术资料不再强制脱敏**；只排除密钥、凭据、无关私人/其他项目内容。详见 [REVIEW_HANDOFF_TASK.md](REVIEW_HANDOFF_TASK.md) 和 [PUBLICATION_RULES.md](PUBLICATION_RULES.md)。无需重扫或重跑 GPU/pytest。GitHub 可读为完成前置，交付后标 `AWAIT_CHATGPT_REVIEW` 并停止，不自动进入 W90。
