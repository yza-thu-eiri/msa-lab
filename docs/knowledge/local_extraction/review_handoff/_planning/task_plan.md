# Stage G 工作计划

## 目标

把已完成 Stage 0–F 的本地 MSA 证据组装为 GitHub 可直接读取、可定位、可复核的 Stage G 原文交接，并在凭据/范围 QA 后提交和推送到 `knowledge/local-codex-extraction`。

## 当前阶段

Phase 7：R2 W04 空末窗修复。

## 阶段

### Phase 1：合同与输入核验

- [x] 快进到远端新版任务分支并确认工作树干净
- [x] 读取 AGENTS、CURRENT_STATE、COACHING_PROTOCOL、active task 与 Stage G 任务/发布规则
- [x] 定位 Stage 0–F 私有输出根并确认远端目标分支可达
- **状态：complete**

### Phase 2：证据映射与结构设计

- [x] 读取统一 catalog、session recovery 与各 Work 私有报告结构
- [x] 映射 1577 sources、52 MSA sessions 与 W04–W06 raw run inputs
- [x] 确定全文/连续摘录/INDEX_ONLY 边界及秘密扫描策略
- **状态：complete**

### Phase 3：交付组装

- [x] 生成 README、source manifest、claim matrix、session chunks/manifest
- [x] 复制 W04–W06 必要 raw config/log/aggregate，并生成 workstream 审查层
- [x] 保留 source lineage、hash、行/step/ordinal locator 与缺口
- **状态：complete**

### Phase 4：独立 QA 与安全检查

- [x] 检查文件范围、大小、UTF-8、行数、source_id 唯一性和 hash
- [x] 执行凭据模式扫描并修正首轮残留
- [x] 核对关键主张到原文/原日志的可达性与 Stage G 验收项
- **状态：complete**

### Phase 5：提交与远端交接

- [x] 只暂存 `review_handoff/` 与 `PROGRESS.md`
- [x] 更新 Stage G 状态为 `AWAIT_CHATGPT_REVIEW`
- [x] commit、普通 push，并核对远端 payload SHA/入口链接
- **状态：complete**

### Phase 6：P0 远端工件缺口修复

- [x] 快进到 reviewer finding commit，并复现本地 168 / tracked 0 / `runs/` ignore 命中
- [x] 只对现有 `review_handoff/runs/` 执行精确 force-add，不重建或改写实验数据
- [x] 将 QA 提升为 Git index 与远端 commit-tree 可达性门禁
- [x] 普通 commit/push，并从远端分支 SHA 核验 168 个文件及 W04/W05/W06 代表对象
- **状态：complete**

### Phase 7：R2 W04 空末窗修复

- [x] 快进到 R2 reviewer finding，并复现三份 JSONL 各只有 1 byte/0 records
- [x] 分别读取 R4/R5/R8 原始日志，确认 `global_step`、指标字段、cadence 与窗口边界
- [x] 修正专项导出逻辑，只重新生成三份末窗 JSONL
- [x] 复算 count/mean/population std，并增加非空、窗口、字段与数值语义 QA
- [ ] 精确提交、普通 push，并取得最终 `PASS_REMOTE`
- **状态：in_progress**

## 关键决策

| 决策 | 理由 |
|---|---|
| planning workspace 放在 `review_handoff/_planning/` | CURRENT_STATE 未声明 active planning；该位置同时满足 skill 与本分支唯一允许写入目录 |
| 不重扫、不重跑实验 | 用户和 Stage G 合同明确要求复用 Stage 0–F；本轮只做读取、转码、复制、索引与 QA |
| 以 1577-source catalog 和 52-session recovery 为 authority | 避免重新发现来源或制造第二套 source identity |

## 已遇到错误

| 错误 | 次数 | 处理 |
|---|---:|---|
| 本机没有 `gh` CLI | 1 | 不重复调用；使用已更新任务卡/用户确认的 PRIVATE 状态，远端 Git 可达性由 `git ls-remote` 核验 |
| 最初在 `/home/ziang/src/work` 未找到私有输出根 | 1 | 改用已知唯一文件名定向查找，定位到 `/home/ziang/.local/share/msa_lab_private/msa_local_evidence_export_20261031` |
| 一条活跃 10/31 JSONL 的当前 SHA 与 Stage F SHA 不同 | 1 | 按 append-only 行边界寻找与 Stage F SHA 完全一致的前缀；manifest 同记当前文件 SHA 与冻结快照 SHA |
| 首轮秘密 QA 残留 6 个 GitHub-token 形态匹配 | 1 | 仅列出命中文件名/数量；发现 redactor 未覆盖 token body 中的下划线，扩展字符集后全量重生成 |
| staged diff check 报 CSV CRLF 为 trailing whitespace | 1 | 生成器与复制路径统一规范为 LF，随后全量重生成、QA 和重新暂存 |
| staged 原会话中发现无关 TNBC 项目的 compacted 快照 | 1 | 改为 exact response-item extracts：保留 session_meta、user/assistant/tool，排除 compacted/system/developer 并在 manifest 计数 |
| 本地 QA 把 ignored runs 工作树文件误报为已交付 | 1 | reviewer 从远端 tree 发现 tracked=0；本轮增加 index/remote tree gate，并仅 force-add 精确 runs 目录 |
| W04 extractor 使用不存在的顶层 `step` | 1 | R2 发现三份末窗导出均为 1-byte 空行；本轮先核对三份原日志 schema，再改用实际字段并增加语义 QA |
