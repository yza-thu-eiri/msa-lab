# Stage G 发现与决策

## 2026-10-31 R2 W04 P0

- 远端 reviewer 确认 R4/R5/R8 三份 `metrics_last20k.jsonl` 均只有换行符；Git 可达性 PASS 未覆盖 JSONL 的非空与数值语义。
- 已定位的候选根因是 exporter 按不存在的顶层 `step` 过滤；仍须分别读取三份原始日志，不能用其他 smoke run 的 schema 替代实际核对。
- 修复范围仅限三份派生末窗文件、对应 exporter/QA 和必要进度/QA 报告；原始日志只读，其他 Stage G 证据不重建。
- 三份原日志实际 schema 均为顶层 `global_step` 与 `extras.routing_kl`；R8 的跨 run 可比量 `extras.fixed_train_pool_routing_kl` 每 100 step 出现一次。
- Stage B1 既有统计口径是严格开区间 `global_step > last_step - 20_000`，终点闭合。故三份 excerpt 都是 cadence=20 的 1000 条原行；R8 其中 200 条含 full-pool KL。
- 新 excerpt 与按该窗口从原日志选出的 bytes 完全一致；原日志 SHA 仍分别为 `013ab448...`、`ec067aa9...`、`62ab9748...`。

## 2026-10-31 P0 reviewer 修复

- `review_handoff/runs/` 的 168 个既有文件仍完整保留在本机，但根 `.gitignore` 的 `runs/` 规则使其全部未进入 Git index；此前“发布 168 个”只证明工作树存在，不证明远端可达。
- reviewer commit `104dd45` 已从远端 tree 独立确认该缺口。修复必须保持原始文件 bytes 不变，只对精确目录 force-add，并让 QA 分别检查 index 对象和远端分支指向的 commit tree。
- 远端门禁不能用本地 `Path.exists()` 替代：应先由 `git ls-remote` 取得远端分支 SHA，再对该 SHA 的 tree 和 blob 做读取检查。

## 已确认要求

- 唯一写入分支：`knowledge/local-codex-extraction`。
- 交付目录：`docs/knowledge/local_extraction/review_handoff/`；另更新 `PROGRESS.md`。
- 必须交付可读原文/原日志，不得只给 PROGRESS 或九份总结。
- 复用 Stage 0–F，不重新扫描、训练、GPU、pytest 或修改原始工件。
- MSA 技术上下文不强制脱敏；认证秘密与无关项目/私人资料禁止提交。
- 完成后 commit + 普通 push，状态为 `AWAIT_CHATGPT_REVIEW`，不进入 W90。

## 已观察事实

- 分支从 `13aaf8e` 快进到 `589b3ee`，远端同分支 SHA 可通过 `git ls-remote` 读取。
- 私有输出根：`/home/ziang/.local/share/msa_lab_private/msa_local_evidence_export_20261031`。
- 私有根已有统一索引、W01/W03/W04/W05/W06/W08/W09 报告、Stage F session recovery 表和组装脚本；Stage G 应直接消费这些产物。
- `gh` CLI 不存在；PRIVATE 状态以用户本轮明确确认和新版任务卡记录为授权前提，不声称本轮通过 GitHub API 重新查询。
- 少数 session 含单条数 MB 的 JSON record；为保持 GitHub 可读性，组装器将这类单行按 UTF-8 边界切成不超过 400KB 的 raw fragments，并在 manifest 记录 source line 与 fragment 顺序。按顺序拼接后必须仍能解析为原 JSON record。

## 已验证

- Stage F 的 52 个 marker matches 中有 5 个 `session_meta.cwd=/mnt/e/Git Repo/TNBC` 假阳性；Stage G 实际发布 47 个 MSA cwd sessions 的真实 `session_meta + user/assistant/tool response_item` 原文摘录。`compacted` 跨项目快照、system/developer context 和强无关 marker records 排除并计数；原 9 个 non-project session 也未上传。
- 1577 行 source manifest 保持 source ID 唯一；141 FULL_TEXT、74 EXCERPT、1362 INDEX_ONLY。
- W04–W06 共发布 168 个 raw/aggregate/manifest 文件；W04 三条关键末窗保存原行，W05 大表保存 hash/index 与 head/tail 切片，W06 保存 28 个 population batch JSON。
- C04/C05 原会话全文包含 authorization、patch/tool 与历史 pytest failure→success 链；本轮不冒充重跑。
- 全量 QA 扫描 342 个非-planning 交付文件：UTF-8 失败 0、chunk hash mismatch 0、JSON record 重组/解析失败 0、高风险凭据模式残留 0。
