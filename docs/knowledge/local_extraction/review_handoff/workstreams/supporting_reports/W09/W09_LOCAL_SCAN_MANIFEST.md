# W09 本地扫描清单

- 执行时间：2026-10-31T07:24:42.420557+00:00 UTC
- 文件 roots：`TASK_REPO_RUNS`、`TASK_REPO_EVIDENCE`
- 会话 roots：`CODEX_SESSIONS`、`CODEX_ARCHIVED_SESSIONS`
- 文件总数：1501；总字节数：3785570472
- runs 文件：1494；evidence 文件：7
- workstream 分类：{'W01;W09': 5, 'W04': 452, 'W05': 116, 'W06': 230, 'W09': 698}
- 会话候选：61；状态：{'READABLE_INDEXED': 8, 'UNREADABLE_NO_APPROVED_DECOMPRESSOR': 53}
- 4 个重点 expected hash：命中 4，相等 4

## Stage F recovery addendum

- 原 53 个 compressed sessions：53/53 内存解码完成。
- decode 状态：51 clean JSONL；2 JSONL with one NUL-only padding line each。
- 项目分类：44 decoded project matches；9 decoded non-project；加原 8 readable project matches，最终 project-readable=52。
- 未保存 plaintext session 文件。

所有普通文件及 checkpoint 均按 bytes 计算 SHA256；未反序列化 checkpoint。会话正文没有复制到报告。

## 逻辑根覆盖

| 逻辑根 | 文件数 | 状态 |
|---|---:|---|
| `evidence/profiler_traces` | 4 | `HASH_VERIFIED` |
| `runs/c06_a_dense_until_stopped` | 638 | `HASH_VERIFIED` |
| `runs/c06_b2_*`（4 个目录及 1 个 console log） | 165 | `HASH_VERIFIED` |
| `runs/c06_b25_frozen_main_lr_sweep` | 287 | `HASH_VERIFIED` |
| `runs/c06_c_historical_paired_audit` | 37 | `HASH_VERIFIED` |
| `runs/c06_d_review_stage100` | 4 | `HASH_VERIFIED` |
| `runs/c06_d_review_trajectory5` | 8 | `HASH_VERIFIED` |
| `runs/c07_prepared` | 23 | `HASH_VERIFIED` |
| `runs/c07_population_interaction` | 28 | `HASH_VERIFIED` |
| `runs/c07_sigill_repro.*` | 1 | `HASH_VERIFIED` |

Git 中四个关注 commit 前缀均可解析为完整 commit；冻结来源 `be0f2c8…` 是本任务分支 HEAD 的祖先。manifest 报告的 commit 仍不能证明历史 worktree clean。
