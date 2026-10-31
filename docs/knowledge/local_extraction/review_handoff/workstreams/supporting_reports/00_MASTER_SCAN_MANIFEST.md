# MSA 本地历史证据提取：私有扫描清单

## Stage 0 基线

- 执行日期：2026-10-31（Asia/Shanghai）
- 私有输出别名：`PRIVATE_EXPORT_20261031`
- 权限：目录模式 `0700`，可写；位于 Git 仓库外。
- 任务工作树别名：`TASK_REPO`
- 任务分支：`knowledge/local-codex-extraction`
- 基线 HEAD：`4b45b73f25a1ec930824c0439d12df5fad4f5dfd`
- 基线 dirty state：clean（`git status --porcelain=v1` 无输出）
- 同项目只读 worktree 别名：`DETACHED_MSA_WORKTREE`
- 同项目 worktree 状态：detached at `eb4d514a1043b254d085c665db4a7c56d6101c76`，clean。

## 白名单

| Root alias | 范围 | 首次访问 | Stage A 处理 |
|---|---|---|---|
| `TASK_REPO_RUNS` | 当前 MSA 仓库的 `runs/` | 可读，发现 C06/C07 目录 | 递归 inventory |
| `TASK_REPO_EVIDENCE` | 当前 MSA 仓库的 `evidence/` | 可读，发现 profiler traces | 递归 inventory |
| `TASK_REPO_GIT` | 当前 MSA Git 元数据与 tracked source | 可读 | 只读 provenance 查询 |
| `DETACHED_MSA_WORKTREE` | Git 登记的同项目 worktree | 可读、clean；未见顶层 `runs/` | 只读 source/provenance 查询 |
| `CODEX_SESSIONS` | Codex 活跃 sessions 根 | 存在、可列目录 | 仅筛选 MSA 项目关联会话，建立最小索引 |
| `CODEX_ARCHIVED_SESSIONS` | Codex archived sessions 根 | 存在、可列目录 | 仅筛选 MSA 项目关联会话，建立最小索引 |

不在以上白名单的 home 目录、其他项目、其他用户目录、ChatGPT 导出和未知备份根不扫描。未提供额外 runs 归档根；此状态记为 `NOT_PROVIDED`，不能解释为永久不存在。

## 安全边界

- 不运行 GPU、训练、pytest 或下载。
- 不加载 `.pt/.pth`；checkpoint 仅允许 stat/hash 与相邻文本元数据。
- 不修改源码、测试、runs、evidence、课程状态或原始会话。
- 原始 session、完整日志、checkpoint、token-level CSV 不进入 Git。
- 当前未提供 ChatGPT 导出，Stage D 保持 `BLOCKED_INPUT_NOT_PROVIDED`。

## Stage A 结果

- W09 artifact catalog：1501 个唯一 source observation，全部完成 bytes SHA256。
- 重点 expected hash：4/4 与实际文件一致。
- Codex session 候选：61；8 个可读且命中 MSA 项目，53 个 `.zst` 因无获准解压器而仅核验压缩 bytes hash。
- 8 个可读会话均为 2026-10-22 至 2026-10-31；较早历史候选集中在不可读 `.zst` 中，因此不能把本轮索引称为完整历史会话覆盖。

## Stage F recovery addendum

- 系统 `libzstd.so.1` 可直接解码标准 frame，无需安装依赖或字典。
- 53/53 个 `.zst` 已在内存中解码；51 个为干净 JSONL，2 个各含一行 NUL-only padding，排除 padding 后所有 35,808 条内容记录均可解析。
- 44 个解码 session 命中 MSA 项目，9 个为非项目 session；连同原 8 个可读项目 JSONL，最终项目可读分母为 52。
- 完整解码正文没有落盘；私有输出只保存 hash、计数、locator 和脱敏事件摘要。
- Stage A 状态：`DONE_WITH_GAPS`。
