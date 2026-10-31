# Stage G 进度

## 2026-10-31

### Phase 7：R2 W04 空末窗修复

- **状态：in_progress**
- 已快进到 R2 finding commit `2aba84c`，并复现 R4/R5/R8 三份 `metrics_last20k.jsonl` 都是 `1 byte / 1 physical line / 0 JSON records`。
- 本轮只读原始日志并重建这三份派生 excerpt；不运行训练、GPU、pytest 或整套 Stage G builder，不改原始实验数据。
- 已分别核对三份原日志 schema/cadence，并为 exporter 增加 `--w04-windows-only` 专项入口；只替换三份 excerpt，未重建 sessions 或其他 runs。
- 新文件各 `1000` 条，并逐字节等于原日志中相应 `(last_step-20000, last_step]` 原行；excerpt SHA：R4 `ecc135a6...`、R5 `9b638c1e...`、R8 `46d398cd...`。
- `PASS_INDEX`：R4 train `n=1000, mean=0.20479926340281962, pop_std=0.00004173431463153981`；R5 train `n=1000, mean=0.20477224043011666, pop_std=0.00003751937105804064`；R8 full-pool `n=200, mean=0.2047953263670206, pop_std=0.00003399636613967931`。均与既有 10 位小数报告一致。
- payload commit `f4b8485867f54f692560abb66595d0596dedabfe` 已普通 push；远端分支指向同一 SHA。
- `PASS_REMOTE`：从远端 commit blob 重新读取三份 JSONL，记录数均为 `1000`；count/mean/population std 与 index 结果完全一致，凭据模式命中 `0`。

### Phase 6：P0 远端工件缺口修复

- **状态：complete**
- 已快进到 reviewer finding commit `104dd45`；工作树此前 clean。
- 已复现：本地 run 文件 `168`，Git tracked run 文件 `0`；代表路径由根 `.gitignore` 第 9 行 `runs/` 命中。
- 本轮不运行 Stage A–F、训练、pytest、GPU 或 Stage G builder；只处理既有 bytes 的 Git 暂存、QA 与远端可达性。
- 仅以 `git add -f -- docs/knowledge/local_extraction/review_handoff/runs/` 暂存既有 run bytes；Git index 与本地 run 文件集合均为 `168`，`git diff --cached --check` 通过。
- QA 已增加 Git index blob 与远端 commit-tree 双门禁；提交前 `PASS_INDEX`，推送 payload 后 `PASS_REMOTE`，高风险凭据模式残留 `0`。
- payload commit `04a1670c3df29b6a6e1f0e0e652bda85755649d3` 已普通 push；`git ls-remote` 返回同一 SHA，远端 tree 中 run 文件 `168`，W06 population batch JSON `28 / 28`，W04 metrics 与 W05 Oracle 代表 blob 可读。

### Phase 1：合同与输入核验

- **状态：complete**
- 当前分支与远端：`knowledge/local-codex-extraction`，本地已快进到 `589b3ee`。
- 工作树在更新前为 clean；未观察到上次中断留下的 attached terminal session。
- 已完整读取 planning skill、CURRENT_STATE、COACHING_PROTOCOL、P3-C01 active task、Stage G 任务和发布规则。
- 已定位私有 Stage 0–F 输出根；未重跑 Stage 0–F、实验、pytest 或 GPU。
- `gh repo view` 因 `gh` 未安装失败；后续不重复此方法。

### Phase 2：证据映射与结构设计

- **状态：complete**
- 下一步读取 Stage F recovery/catalog schema 与原来源 locator，设计一次性组装流程。
- 首次组装在活跃 `2026-10-31T15:20:15` JSONL 上观察到当前文件 SHA 已变化；诊断为 Stage F 后继续追加。改为冻结到 Stage F 已核验 SHA 的精确行前缀，不把本轮内容混入历史证据。
- 首轮 QA 在 6 个 session chunks 中发现 GitHub-token 形态残留；未输出秘密值。根因是 redactor 的 token body 字符集漏掉 `_`，已扩展规则并要求全量重生成、重算 chunk SHA。

### Phase 3：交付组装

- **状态：complete**
- 生成 1577-source manifest、12 条高价值 claim matrix、W01–W09 审查层和可点击 README。
- Stage F 的 52 marker matches 中排除 5 个其他项目 cwd 假阳性；实际发布 47 个 MSA sessions、126 个 chunks。超大单行按 UTF-8 边界拆为 raw fragments，按 manifest 重组后仍能解析为原 JSON record。
- 发布 168 个 W04–W06 raw/aggregate/manifest 文件；未复制 checkpoint/权重/trace 和无必要大表 bytes。

### Phase 4：独立 QA 与安全检查

- **状态：complete**
- 最终 QA：PASS；source ID 1577/1577 unique，published session source 47，chunk hash mismatch 0，无效/不可重组 JSON 0。
- 交付文件 UTF-8 失败 0；高风险凭据模式残留 0。
- 组装阶段在保留的 MSA response-item extracts 中替换 2 个 credential-like 匹配，并逐块登记；其他项目 cwd 假阳性、compacted 与强无关 marker records 未发布。

### Phase 5：提交与远端交接

- **状态：complete**
- 精确暂存路径检查：180 files，越界路径 0；`git diff --cached --check` 通过。
- evidence payload 已提交并推送：`8020114dd50c2093d80d4e5e182e075825a24724`；`git ls-remote` 返回同一 SHA。

## 验证记录

| 检查 | 结果 |
|---|---|
| `git branch --show-current` | `knowledge/local-codex-extraction` |
| 更新前 `git status --short --branch` | clean，tracking origin 同分支 |
| `git ls-remote --heads origin ...` | 远端 SHA `589b3eea78cd3025e69559206884dbf9d205d0c4` |
| 私有输出目录定位 | 成功，含 Stage 0–F 预期交付 |
| Stage G independent QA | PASS：1577 sources、47 published sessions、126 chunks、168 run files、0 secret/TNBC-pattern residual |
| Stage G P0 remote QA | PASS_REMOTE：远端 SHA `04a1670c3df29b6a6e1f0e0e652bda85755649d3`、168 tracked runs、28/28 W06 population JSON、0 secret hits |
