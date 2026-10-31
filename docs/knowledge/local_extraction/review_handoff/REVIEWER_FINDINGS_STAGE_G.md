# ChatGPT Reviewer：Stage G 首轮独立审查（2026-10-31）

> 状态：**PARTIAL_ACCEPT / P0 REMOTE ARTIFACT GAP**。此结论来自对 GitHub 当前远端 **实际 commit tree**、原会话片段、claim matrix、进度、原始构建/QA 脚本的交叉检查；不是简单照搬本地 Codex 的 PASS。

## 1. 已核实的交付

- Stage G payload commit：`8020114dd50c2093d80d4e5e182e075825a24724`；状态更新 commit `7f467faaa60d5f04b1ab722b56b84ae851bcaa97`。
- 远端存在 `sessions/MANIFEST.csv` 与 **126 个** session 文本分块。原始 JSONL 中已实读到真实 learner / assistant / tool 消息，非单纯后期概述。
- `SRC-01517`（2026-09-14）原始会话的 user 消息包含手工分解 gather 的 shape/axis、对 KL `sum(PlogP)-sum(PlogQ)` 的数值边界追问、**明确授权 Codex 实现整个 F 区域**。因此 W03 “learner-led A–E，Codex 实现 F”有直接会话支持；这仅证明当次行为，不等于跨周独立保持。
- `SRC-01503` 等 P1 会话中存在明确 learner 修改、局部授权及 Codex 介入的边界；W01 的 `mixed/hunk-level attribution` 比笼统按 commit 作者归属更准确。
- 47 sessions 的口径比 Stage F 的 52 marker matches 更严格：Stage G 排除 5 个工作目录不属于 MSA 的假阳性。其余 stage 的来源界限（GPT 网页导出缺失、历史 dirty patch 不可恢复）仍需保留。

## 2. P0：声明发布的 168 份 runs 文件没有进入 Git

### 三方核对

1. [README.md](README.md) 声明 `[runs/](runs/)` 已提供 W04/W05/W06 原始运行资料。
2. [00_INDEPENDENT_QA.md](00_INDEPENDENT_QA.md) 声明本地存在 **168** 个可读 run 文件且 QA PASS。
3. **远端 GitHub**：在 `knowledge/local-codex-extraction` 最新 commit 的 recursive Git tree 中，`docs/knowledge/local_extraction/review_handoff/runs/` 下的 tracked 文件数 **0**，`runs/` 目录不存在；`8020114` 的 Git commit file list 同样无一条 `/review_handoff/runs/`。

### 原因已经定位

- 仓库根目录 [`.gitignore`](https://github.com/yza-thu-eiri/msa-lab/blob/knowledge/local-codex-extraction/.gitignore) 包含 **`runs/`** 规则，匹配嵌套的 `review_handoff/runs/`。
- [`_planning/build_stage_g.py`](_planning/build_stage_g.py) 确实将 raw run 文本写入 `review_handoff/runs/`；本地 QA 使用 `OUT.rglob` 检查工作目录文件，而不是 Git index 或远端对象。
- `_planning/progress.md` 的 Phase 5 记载「精确暂存路径检查：180 files」；真实 `8020114` 提交只有 180 项左右的非 runs 文件。因此当时**本地存在不等于已 staged/pushed**。

### 必须做的最小修复（不要重跑 Stage A–F）

1. 保持本机原始工件与 Stage G 已生成文件不变；先 `git status --short`、`git check-ignore -v docs/knowledge/local_extraction/review_handoff/runs/W04/<实际文件>`，确认规则。
2. 对 `docs/knowledge/local_extraction/review_handoff/runs/` 下 **已经通过凭据检查的 168 份技术文本文件**，逐目录/受控路径以 `git add -f -- docs/knowledge/local_extraction/review_handoff/runs/` 强制暂存。不要使用 `git add -f .`；不得加入 `.pt`/权重/私有全集。
3. 复核 `git diff --cached --name-only`、`git ls-files -- docs/knowledge/local_extraction/review_handoff/runs/` 数量及文件名、文件大小/凭据检查、`git diff --cached --check`；应达到所声称的 168 份，不能只数本地 `Path.exists()`。
4. 修改 `_planning/qa_stage_g.py`：除本地 OUT 存在检查外，**增加 Git tracked/staged/remote 可达性 Gate**：确认每个 `publication_status=FULL_TEXT/EXCERPT` 的 `review_path` 实际可从提交读取（特别是 runs 文件）；检查 claim matrix 每个 `evidence_path` 可达，不能再在 `runs/` 整目录缺失时报告 PASS。
5. 普通 commit/push 到 `knowledge/local-codex-extraction`，不得 force push。最后从 **远端 Git Tree 或 GitHub API** 核验 `runs/` 的实际 tracked 文件数和 W04 的 `metrics_last20k.jsonl`、W05 的 Oracle JSON、W06 28 个 population JSON 可读，才把 Stage G 设为完整待审。

此错误是**交付层缺陷**，不证明 Stage B1–B3 的本地历史数据有问题；但在修复前，我无法独立按原始 run 审核 W04/W05/W06 的数值主张。

## 3. P1：交付质量与 QA 强度

- `00_CLAIM_EVIDENCE_MATRIX.csv` 仅列 **12** 条高价值主张，覆盖 W01/W03/W04/W05/W06；W02/W07/W08/W09 虽有索引与 `workstreams/` 入口，尚未形成同等粒度的主张→原始会话/文档/来源对照。**这不妨碍先修 P0**；之后需逐 Work 抽查，而不是直接认为 9 个 Work 全部验收。
- 九份 `workstreams/WXX_*.md` 是短入口，不是所有技术结论的完整证明。可继续使用 `workstreams/supporting_reports/` 中已有详细报告，但关键学习归属要指向实际 user/tool event（例如 `SRC-01517` 原始 user 授权），不能只链接二次报告。
- `_planning/qa_stage_g.py` 的 PASS 验证的是本地文件存在、JSON 解析、chunk hash、基础秘密模式和部分结构约束；**不是远端文件完整性，也不是所有科学主张已独立复算**。修正 QA 的表述与前置条件。

## 4. 分项处理意见

| 范围 | 本轮 reviewer 结论 | 下一步 |
|---|---|---|
| W01/W02/W03/W08 的本地 Codex 会话来源 | **原会话可读，证据恢复取得实质成果；高价值事件可以逐条审查** | 继续精细归属审阅，不升级成延迟记忆已掌握 |
| W04/W05/W06 原始运行材料 | **REMOTE_BLOCKED（P0）**，不是结论判假 | 修复 `runs/` Git ignore 导致的漏提交，再逐值抽查 |
| W07 | **PARTIAL** | S08 独立会话与 S09 GPU 证据仍未获得，保持来源限制 |
| W09 | **索引/来源登记已到远端，run byte-level 远端可达性不足** | 待 P0 修复后再核查 Git SHA/运行身份与聚合 |
| Stage D ChatGPT 网页原始对话 | **BLOCKED_INPUT_NOT_PROVIDED** | 不以 Codex 原会话代替 |

**下一轮验收口径**：修复远端缺失的 168 run 文件，更新真正检查 Git tree 的 QA，然后由 ChatGPT Reviewer 继续核对 W04–W06 真实原始指标、W01–W03 用户/Codex 贡献边界，并决定是否可交付给各独立 WXX 做总结修订。**不要重做 A–F，不自动合并 W90。**
