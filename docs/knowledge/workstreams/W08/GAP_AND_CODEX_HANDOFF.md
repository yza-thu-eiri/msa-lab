# W08 · GAP_AND_CODEX_HANDOFF：GPT 归档缺口与本地 Codex 只读提取

> 输出日期：2026-10-31。此文是**待执行任务说明**，不是本地 Codex 取证已完成。对话事件见 [EVENT_LEDGER](EVENT_LEDGER.md)。

## 一、GPT/已归档对话：优先级最高，但当前未实现全量枚举

| 待补 | 当前状况 | 唯一合适来源 | 验收标准 |
|---|---|---|---|
| 2026-07-28 至 08-02 P1 C01–C04 原始问答 | 找到带时间戳用户行为，缺连续 message / correction chain | ChatGPT 原始聊天及其归档导出 | 可辨用户独立回答 vs AI 提示后回复，保留日期/线程定位 |
| 08-26 至 09-04 P1 C04/C05 Profiler 复学 | 找到局部 user 事件和二次复盘，不是完整讨论 | ChatGPT 原始聊天及其归档 | 真实初始判断、反例、修改后理解；避免反向归因 |
| 09-03 至 09-16 P2 C01–C05 | C02/C03 有可见片段，C04/C05 概述过稀疏 | ChatGPT 原始聊天及其归档 | 每章多个完整认知转折，不只标题/“继续” |
| 10 月 C06/C07 方法学推演 | 仓库 Findings 很详细，但网页真实用户辩论未完整恢复 | ChatGPT 原始聊天及其归档；Codex 只能补工程端 | 区分用户提出的实验判别式、AI 提议、用户实际修改 |
| P3 S01–S08 | S01、S07、S08 有带时间戳摘要，S02–S06 的用户实际作答缺失 | ChatGPT 原始聊天及其归档 | 独立推导/纠正/系统 cost model 的连续片段 |
| “已归档”筛选 | 当前历史检索返回内容**未标记 archived 状态** | 具有归档元数据的 ChatGPT 导出/界面记录 | 记录真实 archived 状态；**不得据猜测填 yes/no** |

**重要：我们没有得到可以枚举 ChatGPT 已归档对话的专用接口**；已经查询历史上下文，但不能说“归档已全部检查完”。不要求用户此刻人工逐个打开。将 GPT-only 缺口冻结保留。

## 二、本地 Codex 的可执行补充任务（未来批量交付）

在具备本地仓库权限的 Codex 中执行以下只读检查。**不需要等待 GPT 归档恢复才做这些工程端取证**。

### Scope A：找出真实历史会话入口

1. 核查仓库真实路径与 Git 状态；检查 `~/.codex/sessions`、`~/.codex/archived_sessions`、本机 Codex 安装版本对应的历史/归档目录，允许存在多用户目录/WSL 主机；**不假设路径一定存在**。
2. 只枚举与 `msa-lab` 目录或其 Git SHA、明确任务名关联的会话。记录可重定位的本地 session 名称、时间范围和是否可读；对无法访问或私密会话只记录 `UNAVAILABLE`。
3. 若发现本机缓存有已授权的 GPT 导出文件，可以报告“发现可能的导出”和本地位置，但**不要读取/上传完整私人聊天**；不允许 Codex 猜测 GPT 原话。

### Scope B：按认知事件追查本地证据

| 优先级 | 搜索目标 | 期望能验证的具体问题 |
|---|---|---|
| A1 | P1-C01 support & P1-C02 masked dense | 第一次 `block_ids→token_ids→causal visibility→scatter_add` 的 learner 方案，validator/empty support 如何解决；与 IDE/debug 问题区分 |
| A2 | P1-C04 backward | 8/2 梯度路径数与 duplicate、8/26 以后 grouped state/dV/dK/dQ/scatter、注释由谁写、是否做过新题 |
| A3 | P1-C05 profiler | 谁设定了 CPU/CUDA schedule、record_shapes、capture scope、event/trace；历史 stdout/trace 实际存在性 |
| A4 | P2-C01/C02 | Mask-before-BlockMax、local forced +inf、stable tie、-inf validity、Nb sentinel→-1 实现时间线；最初不通过的具体错误和最窄修复 |
| A5 | P2-C03/C04/C05 | 参数 ownership、`block_ids` 边界、`aux`、detach/KL、FULL/SPARSE、global_step resume：哪些由用户决定，哪些 AI/Codex 代写 |
| B1 | P2-C06/C07 | 用户设计的受控实验与实验运行证据分开；checkpoints / logs 只需路径、manifest 和版本，不上传原始模型/语料 |
| B2 | P3-C01 | 是否真的已运行 S09 GPU case；不能拿 S08 课堂推导替代 |

### Scope C：输出格式与安全

生成 `W08_LOCAL_CODEX_EVENT_SUPPLEMENT.md`，每条按：

```text
ID / chapter / local timestamp
source_kind: SESSION_VERBATIM | GIT_DIFF | RUN_LOG | RETROSPECTIVE | UNKNOWN
source_locator: relative path / session ID / SHA / line / timestamp（不暴露隐私）
learner_statement_or_action: 能确认的最小行为；没有就 UNKNOWN
Codex_intervention: 解释、提示、脚手架、代写或 review（按真实记录）
change_or_misconception: 错误→修正；无法确认时 UNKNOWN
proof_ceiling: 能证明代码改动、运行、当场作答、无提示恢复中的哪一层
duplicate_in_repo: 已存档材料位置（有则只引用）
```

末尾列 `found/not_found/not_accessible`，来源按 session vs git vs run 各自分母；无法枚举总体时**禁止伪造覆盖率**。不要执行训练/GPU 长测试，不改 `src/tests/CURRENT_STATE`，不上传原始 session、私密日志、checkpoint，不自动合并任何分支。

### 与 W09 的边界

本地 session/patch/stdout 的事实 owner 最终属于 W09；W08 只接收**去隐私、细粒度学习行为**。如果本地 Codex 无法判断原始用户主动回答是否来自 **ChatGPT 网页端**，一律 `UNVERIFIED`，不可冒充 GPT 对话。
