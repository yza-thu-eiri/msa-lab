# GitHub 数据交接与权限规则（Stage G 修订版）

> **用户最新授权（2026-10-31）**：已确认 `yza-thu-eiri/msa-lab` 为 PRIVATE 仓库。用户希望 ChatGPT 能通过 GitHub 直接审查本地 Codex 提取的**充分、完整、可追溯**的 MSA 技术证据，明确表示**审查必需的 MSA 原始技术资料不要求脱敏**。
>
> 本文件的 Stage G 权限**优先于**更早任务中「仅提交脱敏摘要」「原始 session 和日志不得 push」的默认安排。该放宽只限 `knowledge/local-codex-extraction` 分支 `docs/knowledge/local_extraction/review_handoff/` 目录，不影响其余 worker、正式课程与其他分支。

## 交付分类

| 类别 | 示例 | Stage G 是否允许提交 |
|---|---|---|
| A：与 MSA 相关的真实会话原文 | 真实 learner/Codex user/assistant/tool 轮次、JSONL、技术异常、补丁建议、时间戳/本机原始路径 | **允许；无需统一脱敏**，但仅限任务关联，必要时分块提供 |
| B：真实实验原文 | `config.json`、`run_manifest.json`、需要的 `metrics.jsonl` 区间、聚合 CSV、研究结果 JSON、测试 stdout 的相关原段 | **允许**，按 reviewer 可读的 UTF-8 形式提交 |
| C：本地已提取的完整报告 | W01/W03/W08 event ledger、W04/W05/W06 数值表、W09 catalog、QA、hash 与来源映射 | **必须交付充分细节**，不能只上传 PASS 统计 |
| D：暂不需要的大体积资产 | checkpoint/权重、原始语料、全量高密度 token 表、原始 GPU trace 等 | **默认索引 + hash + 必要文本片段**；只有审查确有需求才商定附加文件，避免 Git/接口不可读 |
| E：认证秘密与无关隐私 | API token、密码、SSH 私钥、cookies、第三方凭据；非 MSA 的个人或其他项目会话 | **禁止直接提交**；秘密字段单独剔除，非 MSA 会话不上传 |
| F：ChatGPT 网页完整导出 | 其它 Project/个人聊天和账号数据的原始全集 | **未获本阶段输入授权，不提交**；将来用户提供经范围选择的 MSA 对话再单独处理 |

**原则**：技术信息不强制匿名，不以“敏感”之名删去能证明关键机制、用户行动或错误→修正链的部分；只保护认证秘密与不相干的数据。

## 允许的 Git 修改与本机只读边界

**Git 修改权限**：本分支 `docs/knowledge/local_extraction/review_handoff/` 下的交接文本/证据文件、`PROGRESS.md`（记录 Stage G 实际进展）、以及用户/ChatGPT 明确要求的任务协议更新。

**本机源只读**：原训练仓库其它 worktree 的 `src/`、`tests/`、`runs/`、原 Codex session、原 checkpoint、历史 Git 记录均不修改。将其中**被授权 MSA 技术资料复制出一份**到 review_handoff 不等于修改原始载体。

**继续禁止**：修改 `CURRENT_STATE.md`、旧课程 Findings/Progress、冻结 Reference、W01–W09 各分支正文、W90；重训、GPU、pytest、任意 merge/rebase/reset/clean/force push。处理此批交接的文档 parsing/分块/索引校验允许执行，但不得宣称为重新实验。

## 证据审查要求

- 真实 source ID、原始相对路径或 session locator、Git SHA、run id、时间戳、line/step 区间、来源 hash 与提交文本的对应关系要保留。
- **原始记录 ≠ 解释性总结**：能提供完整的相关原始 user→assistant→tool 片段就提供；用户/模型的行为不要混写，历史工具执行不冒充本轮实际运行。
- 历史数字明确标 `DOCUMENT_REPORTED` / `OBSERVED_LOCAL` / `HASH_VERIFIED` / `RECOMPUTED_FROM_LOG` / `SESSION_VERBATIM`；给出计算分母、口径和支持文件的相对链接。
- 允许文件分块，但要在 `MANIFEST.csv` 中标注原位置、块顺序、原始 sha、chunk hash、遗漏的行/字段和遗漏原因。**只提交 .zst/.zip 而没有 reviewer 可读原文，不满足交接。**
- 原始记录如含 token/密码，**仅遮盖秘密字段**并登记 `REDACTED_SECRET`；其余技术内容保持原样，不静默改写。
- 仓库私有不等于绝对保密：提交会留在 Git 历史，并可被有仓库权限的人读取。交接时验证 private 状态，防止未来公开/镜像。不得把有秘密信息的文件先提交后删除，因为 Git 历史仍可能保留原内容。

## Stage G 提交前自检

1. `git status --short` + `git diff --name-only`：仅允许的交接目录与 `PROGRESS.md`；如旧工作树脏，停止并报告，不自动清理。
2. 检查待提交文件确实属于 MSA，并且主要原文可通过 GitHub connector 以文本拉取；尽可能把单个大文本块控制在 200–500KB。
3. 对秘密做文件级/行级扫描（注意凭据可能位于工具输出、环境 dump、URL query）；没有秘密再暂存。账号用户名、正常项目路径、技术原话**无需机械脱敏**。
4. 核查 source ID、行数、原始 hash、chunk hash、来源角色与 run/horizon/precision/denominator；任何已知差异保留。
5. `git add` **精确路径**，普通 commit/push 到 `knowledge/local-codex-extraction`，不 force、不向其它分支推送；附 README、manifest、QA 与远端可读链接。

## 完成含义

Stage G 完成表示**远端能审查本地证据**；它本身不等于学习总结已经通过、历史运行已经重现，或有授权启动 W90。ChatGPT Reviewer 仍需独立阅读、抽查与建议修订。
